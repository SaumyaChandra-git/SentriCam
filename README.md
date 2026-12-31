# SentriCam

A local camera-streaming web app that detects people with YOLO and logs presence events with snapshots.

## Features

- Live MJPEG stream of a webcam or video file in the browser
- One capture thread shared by all viewers
- Person detection with YOLO11 nano, with an on/off toggle shared by all viewers
- Presence events saved to SQLite with time, confidence and snapshot
- A new event only after at least 10 seconds of absence
- Latest 10 events on the page, shown in local time
- Automatic retry if the video source is unavailable

## How it works

```mermaid
flowchart LR
    S[Webcam or video file] --> C[Capture thread]
    C -->|latest raw frame| D[Detection thread: YOLO]
    D -->|boxes| C
    C -->|latest JPEG| F[Flask /video]
    F --> B[Browser viewers]
    D -->|new presence| E[(SQLite + snapshots)]
    E --> P[Events panel]
```

Capture and detection run in separate threads, so slow inference does not block the stream. The detector keeps only the newest frame and skips older ones.

## Tech stack

Python, Flask, OpenCV, Ultralytics YOLO, PyTorch, SQLite, pytest

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/SaumyaChandra-git/SentriCam.git
cd SentriCam
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The model file is downloaded automatically on first use.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VIDEO_SOURCE` | `0` | Camera index or video file path |
| `INFERENCE_FPS` | `5` | Maximum detections per second |
| `TORCH_NUM_THREADS` | `2` | CPU threads used by PyTorch |
| `SENTRYCAM_DATA_DIR` | project folder | Existing folder for the database and snapshots |

Example: `$env:INFERENCE_FPS = "3"`, then start the app.

## Tests and benchmark

```powershell
pip install -r requirements-dev.txt
python -m pytest
python benchmark.py
```

Close `app.py` before running the benchmark, because it starts its own server.

## Performance

Measured on one laptop with local viewers, 30 seconds per case. CPU 100% equals one core.

**Before optimisation** (no inference limit, default PyTorch threads), detection on:

| Viewers | FPS per viewer | Inferences/s | CPU (%) |
|---:|---:|---:|---:|
| 1 | 28.70 | 11.40 | 590.8 |
| 5 | 28.46 | 11.77 | 598.8 |
| 10 | 29.57 | 12.87 | 615.9 |

**After optimisation** (5 inferences/s limit, 2 PyTorch threads):

| Viewers | Detection | FPS per viewer | Inferences/s | CPU (%) | Memory (MiB) |
|---:|:---|---:|---:|---:|---:|
| 1 | On | 29.07 | 4.87 | 169.1 | 376.7 |
| 5 | On | 28.90 | 4.90 | 173.7 | 376.1 |
| 10 | On | 28.20 | 4.90 | 179.7 | 379.3 |
| 1 | Off | 28.10 | 0.00 | 13.0 | 381.3 |
| 5 | Off | 28.30 | 0.00 | 19.1 | 370.1 |
| 10 | Off | 27.17 | 0.00 | 23.3 | 253.4 |

Detection CPU use fell by about 70%. The inference limit alone gave only about a 10% reduction; limiting PyTorch threads made the larger difference.

## Limitations

- Detects that a person is present, not who they are
- A second person arriving while someone is in view does not create a new event
- A very brief appearance may be missed
- Built for local use: no authentication, and it uses Flask's development server
- Snapshots are stored on disk with no automatic cleanup

Use it only where people know they are being recorded.

## Licence note

This project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.
