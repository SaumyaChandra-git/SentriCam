import sys
from queue import Empty, Queue
from unittest.mock import Mock

import pytest

from detector import Detector


@pytest.mark.parametrize("rate, interval", [(None, 0.2), ("2", 0.5)])
def test_rate_limit_uses_latest_frame(monkeypatch, rate, interval):
    monkeypatch.delenv("INFERENCE_FPS", raising=False)
    if rate:
        monkeypatch.setenv("INFERENCE_FPS", rate)
    now = 0
    monkeypatch.setattr("detector.monotonic", lambda: now)
    predictions = Queue()
    result = Mock()
    result.boxes.xyxy.int.return_value.cpu.return_value.tolist.return_value = []

    def predict(frame, **kwargs):
        predictions.put(frame)
        return [result]

    module = Mock()
    module.YOLO.return_value.predict.side_effect = predict
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    detector = Detector(Mock())
    detector.set_enabled(True)
    try:
        detector.submit(1)
        assert predictions.get(timeout=2) == 1
        now = interval - 0.01
        detector.submit(2)
        with pytest.raises(Empty):
            predictions.get(timeout=0.05)
        with detector._ready:
            now = interval
            detector.submit(3)
        assert predictions.get(timeout=2) == 3
    finally:
        detector.close()
