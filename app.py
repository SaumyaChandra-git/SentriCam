import os

from flask import Flask, Response, render_template, request

from camera import Camera

app = Flask(__name__)
source = os.getenv("VIDEO_SOURCE") or "0"
camera = Camera(int(source) if source.isdecimal() else source)


@app.get("/")
def index():
    return render_template("index.html", detection=camera.detector.status())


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
    try:
        app.run(host="127.0.0.1", debug=False, threaded=True)
    finally:
        camera.close()
