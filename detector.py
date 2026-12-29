import logging
import os
from datetime import datetime, timezone
from math import isfinite
from threading import Condition, Thread
from time import monotonic

import torch

from presence import Presence


class Detector:
    """A single replaceable input slot keeps slow inference off the capture path."""

    def __init__(self, events):
        rate = float(os.getenv("INFERENCE_FPS", "5"))
        if not isfinite(rate) or rate <= 0:
            raise ValueError("INFERENCE_FPS must be a positive finite number")
        self._interval = 1 / rate
        self._events = events
        self._presence = Presence()
        self._ready = Condition()
        self._worker = None
        self._closed = False
        self._enabled = False
        self._state = "Off"
        self._generation = 0
        self._inferences = 0
        self._pending = None
        self._boxes = []

    def status(self):
        with self._ready:
            return {"enabled": self._enabled, "state": self._state,
                    "inferences": self._inferences}

    def reset(self):
        with self._ready:
            # Discard results still in flight after toggling or reconnecting.
            self._generation += 1
            self._presence.pause(monotonic())
            self._pending = None
            self._boxes = []
            if self._enabled:
                self._state = "Waiting for detection"

    def set_enabled(self, enabled):
        with self._ready:
            if self._closed or enabled == self._enabled:
                return
            self._enabled = enabled
            self.reset()
            if not enabled:
                self._state = "Off"
            elif self._worker is None:
                self._worker = Thread(target=self._run, name="detection", daemon=True)
                self._worker.start()

    def submit(self, frame):
        with self._ready:
            if self._closed or not self._enabled:
                return []
            self._pending = frame, monotonic(), datetime.now(timezone.utc)
            self._ready.notify()
            return self._boxes

    def _run(self):
        model = None
        next_start = monotonic()
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                generation = self._generation
                if model is None:
                    self._state = "Loading model"
                else:
                    # Release the lock while waiting so capture can replace the frame.
                    remaining = next_start - monotonic()
                    if remaining > 0:
                        self._ready.wait(timeout=min(remaining, 60))
                        continue
                    frame, observed, timestamp = self._pending
                    self._pending = None

            try:
                if model is None:
                    from ultralytics import YOLO

                    threads = int(os.getenv("TORCH_NUM_THREADS", "2"))
                    torch.set_num_threads(threads)
                    model = YOLO("yolo11n.pt")
                    # Ultralytics resets CPU threads during device selection.
                    model.add_callback("on_predict_start", lambda _: torch.set_num_threads(threads))
                    continue  # Pick up the newest frame after loading.
                next_start = monotonic() + self._interval
                result = model.predict(frame, classes=[0], verbose=False)[0]
                boxes = result.boxes.xyxy.int().cpu().tolist()
                confidence = result.boxes.conf.max().item() if boxes else None
            except Exception:
                logging.exception("Person detection failed")
                with self._ready:
                    if generation == self._generation:
                        self.set_enabled(False)
                        self._state = "Detection failed. Turn on to retry."
                continue

            with self._ready:
                self._inferences += 1
                if generation != self._generation:
                    continue
                self._boxes = boxes
                self._state = "On"
                save = self._presence.observe(bool(boxes), observed)

            # Never hold the capture lock while encoding or writing to disk.
            if save:
                try:
                    self._events.save(frame, timestamp, confidence)
                except Exception:
                    logging.exception("Could not record presence")
                    with self._ready:
                        self._presence.armed = True

    def close(self):
        with self._ready:
            self._closed = True
            self.reset()
            self._ready.notify_all()
        if self._worker:
            self._worker.join(timeout=2)
