import logging
from threading import Condition, Event, Thread
from time import monotonic

import cv2

from detector import Detector

logger = logging.getLogger(__name__)


class Camera:
    """One producer publishes the latest JPEG to all viewers in this process."""

    def __init__(self, source, events):
        self.source = source
        self.detector = Detector(events)
        self._changed = Condition()
        self._stop = Event()
        self._worker = Thread(target=self._capture, name="capture", daemon=True)
        self._jpeg = None
        self._sequence = 0

    def start(self):
        with self._changed:
            if not self._stop.is_set() and not self._worker.is_alive():
                self.detector.set_enabled(True)
                self._worker.start()

    def frames(self):
        seen = 0
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._stop.is_set() or self._sequence != seen
                )
                if self._stop.is_set():
                    return
                seen, jpeg = self._sequence, self._jpeg
            # A slow HTTP client must never hold the producer's lock.
            yield jpeg

    def _capture(self):
        while not self._stop.is_set():
            try:
                capture = cv2.VideoCapture(self.source)
                try:
                    if capture.isOpened():
                        self._publish(capture)
                finally:
                    self.detector.reset()
                    capture.release()
            except cv2.error:
                logger.exception("OpenCV capture error")
            if not self._stop.is_set():
                logger.warning("Source unavailable or ended. Reopening in one second.")
                self._stop.wait(1)

    def _publish(self, capture):
        interval = 0
        if isinstance(self.source, str):
            fps = capture.get(cv2.CAP_PROP_FPS)
            interval = 1 / fps if fps > 0 else 1 / 30

        while not self._stop.is_set():
            started = monotonic()
            ok, frame = capture.read()
            if not ok or frame is None:
                return
            boxes = self.detector.submit(frame)
            if boxes:
                frame = frame.copy()
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                return
            with self._changed:
                self._jpeg = buffer.tobytes()
                self._sequence += 1
                self._changed.notify_all()
            if interval:
                self._stop.wait(max(0, interval - (monotonic() - started)))

    def close(self):
        with self._changed:
            self._stop.set()
            self._changed.notify_all()
        self.detector.close()
        if self._worker.is_alive():
            self._worker.join(timeout=2)
