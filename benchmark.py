"""Run with python benchmark.py. Uses the same VIDEO_SOURCE as app.py."""

import argparse
import logging
import multiprocessing as mp
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep

import psutil
import requests


def serve(pipe, stop, directory):
    # Keep model messages out of the Markdown report.
    sys.stdout = sys.stderr
    os.environ["SENTRYCAM_DATA_DIR"] = directory
    from werkzeug.serving import make_server
    from app import app, camera

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        with make_server("127.0.0.1", 0, app, threaded=True) as server:
            server.timeout = 0.2
            pipe.send(server.server_port)
            while not stop.is_set():
                server.handle_request()
    finally:
        camera.close()


def viewer(url, ready, stop, counts, index):
    with requests.get(url + "/video", stream=True, timeout=10) as response:
        response.raise_for_status()
        tail = b""
        # Count complete JPEGs, including end markers split across HTTP chunks.
        for chunk in response.iter_content(65536):
            if stop.is_set():
                return
            data = tail + chunk
            tail = data[-1:]
            completed = data.count(b"\xff\xd9")
            if completed:
                counts[index] += completed
                ready.set()
    raise RuntimeError("Video stream ended unexpectedly")


def detection(url, enabled=None):
    if enabled is None:
        response = requests.get(url + "/detection", timeout=5)
    else:
        response = requests.post(url + "/detection", json={"enabled": enabled}, timeout=5)
    response.raise_for_status()
    state = response.json()
    if not state["enabled"] and state["state"] != "Off":
        raise RuntimeError(state["state"])
    return state


def measure(url, process, viewers, enabled, seconds):
    counts = [0] * viewers
    ready = [Event() for _ in counts]
    stop = Event()
    with ThreadPoolExecutor(max_workers=viewers) as pool:
        clients = [pool.submit(viewer, url, signal, stop, counts, i)
                   for i, signal in enumerate(ready)]
        try:
            for signal, client in zip(ready, clients):
                if not signal.wait(12):
                    if client.done():
                        client.result()
                    raise TimeoutError("No frames received. Check VIDEO_SOURCE.")
            sleep(1)  # Let connections settle outside the measured interval.
            before = detection(url)["inferences"]
            process.cpu_percent()
            baseline = counts.copy()
            start = monotonic()
            memory = []
            while (remaining := seconds - (monotonic() - start)) > 0:
                sleep(min(1, remaining))
                memory.append(process.memory_info().rss)
                for client in clients:
                    if client.done():
                        client.result()
            elapsed = monotonic() - start
            frames = [n - old for n, old in zip(counts, baseline)]
            cpu = process.cpu_percent()
            state = detection(url)
            runs = state["inferences"] - before
            if state["enabled"] != enabled or min(frames) == 0:
                raise RuntimeError("Detection changed or video stalled during benchmark")
            mode = "On" if enabled else "Off"
            print(f"| {viewers} | {mode} | {mean(frames)/elapsed:.2f} | "
                  f"{runs/elapsed:.2f} | {cpu:.1f} | {mean(memory)/2**20:.1f} |", flush=True)
        finally:
            stop.set()


def benchmark(seconds, directory):
    receiver, sender = mp.Pipe(duplex=False)
    stop = mp.Event()
    server = mp.Process(target=serve, args=(sender, stop, directory))
    server.start()
    sender.close()
    try:
        if not receiver.poll(60):
            raise TimeoutError("Server startup timed out")
        url = f"http://127.0.0.1:{receiver.recv()}"
        process = psutil.Process(server.pid)
        print("| Viewers | Detection | Avg FPS/viewer | Inferences/s | Server CPU (%) | Avg RSS (MiB) |")
        print("|---:|:---|---:|---:|---:|---:|", flush=True)
        for enabled in (True, False):
            state = detection(url, enabled)
            deadline = monotonic() + 90
            while enabled and state["state"] != "On":
                if monotonic() >= deadline:
                    raise TimeoutError("No inference results. Check VIDEO_SOURCE and YOLO.")
                sleep(0.25)
                state = detection(url)
            for viewers in (1, 5, 10):
                measure(url, process, viewers, enabled, seconds)
    finally:
        receiver.close()
        stop.set()
        server.join(5)
        if server.is_alive():
            server.terminate()
            server.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=30, help="seconds per case (default 30)")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    with TemporaryDirectory() as directory:
        benchmark(args.seconds, directory)
