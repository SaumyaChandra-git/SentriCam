import atexit
import os

from flask import Flask, Response, render_template, request, send_from_directory

from camera import Camera
from presence import EventStore

app = Flask(__name__)
source = os.getenv("VIDEO_SOURCE") or "0"
events = EventStore(os.getenv("SENTRYCAM_DATA_DIR", app.root_path))
camera = Camera(int(source) if source.isdecimal() else source, events)
camera.start()
atexit.register(camera.close)


@app.get("/")
def index():
    return render_template("index.html", detection=camera.detector.status(), events=events.latest())


@app.get("/events")
def latest_events():
    return render_template("_events.html", events=events.latest())


@app.get("/snapshots/<filename>")
def snapshot(filename):
    return send_from_directory(events.root / "snapshots", filename)


@app.route("/detection", methods=["GET", "POST"])
def detection():
    if request.method == "POST":
        data = request.get_json()
        if not isinstance(data, dict) or not isinstance(data.get("enabled"), bool):
            return {"error": "Expected a boolean enabled field"}, 400
        camera.detector.set_enabled(data["enabled"])
    return camera.detector.status()


def generate_frames():
    for jpeg in camera.frames():
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


@app.get("/video")
def video():
    return Response(
        generate_frames(), content_type="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False, threaded=True)
