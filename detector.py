import logging
from threading import Condition, Thread


class Detector:
    """A single replaceable input slot keeps slow inference off the capture path."""

    def __init__(self):
        self._ready = Condition()
        self._worker = None
        self._closed = False
        self._enabled = False
        self._state = "Off"
        self._generation = 0
        self._pending = None
        self._boxes = []

    def status(self):
        with self._ready:
            return {"enabled": self._enabled, "state": self._state}

    def reset(self):
        with self._ready:
            # Discard results still in flight after toggling or reconnecting.
            self._generation += 1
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
            self._pending = frame
            self._ready.notify()
            return self._boxes

    def _run(self):
        model = None
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                generation = self._generation
                if model is None:
                    self._state = "Loading model"
                else:
                    frame, self._pending = self._pending, None

            try:
                if model is None:
                    from ultralytics import YOLO

                    model = YOLO("yolo11n.pt")
                    continue  # Pick up the newest frame after loading.
                print("Running inference", flush=True)
                result = model.predict(frame, classes=[0], verbose=False)[0]
                boxes = result.boxes.xyxy.int().cpu().tolist()
            except Exception:
                logging.exception("Person detection failed")
                with self._ready:
                    if generation == self._generation:
                        self.set_enabled(False)
                        self._state = "Detection failed. Turn on to retry."
                continue

            with self._ready:
                if generation == self._generation:
                    self._boxes = boxes
                    self._state = "On"

    def close(self):
        with self._ready:
            self._closed = True
            self.reset()
            self._ready.notify_all()
        if self._worker:
            self._worker.join(timeout=2)
