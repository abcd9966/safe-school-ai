from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import inference as inference_module
from safeschool.vision.smoke_fire_detector import SmokeFireDetection, YoloSmokeFireDetector


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: tuple[float, float, float, float]) -> None:
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [xyxy]


class _FakeBoxes:
    def __init__(self, boxes: list[_FakeBox]) -> None:
        self._boxes = boxes

    def __len__(self) -> int:
        return len(self._boxes)

    def __iter__(self):
        return iter(self._boxes)


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes | None, names: dict[int, str]) -> None:
        self.boxes = boxes
        self.names = names


class _FakeYOLO:
    last_instance: _FakeYOLO | None = None

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.predict_calls: list[dict] = []
        self.next_result = _FakeResult(boxes=None, names={})
        _FakeYOLO.last_instance = self

    def predict(self, images, conf, device, verbose, **precision):  # noqa: ANN001 - test ikizi
        # Ultralytics surumune gore FP16 istegi `quantize=16` veya `half=True` gelir.
        half = precision.get("quantize") == 16 or bool(precision.get("half"))
        self.predict_calls.append(
            {"image": images[0], "conf": conf, "device": device, "verbose": verbose, "half": half}
        )
        return [self.next_result]


def test_detect_forwards_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5, device="cuda")

    detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] == "cuda"


def test_detect_auto_device_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5, device="auto")

    detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] is None


def test_detect_returns_detections_from_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    fake.next_result = _FakeResult(
        boxes=_FakeBoxes([_FakeBox(1, 0.9, (10.0, 20.0, 30.0, 40.0))]),
        names={0: "smoke", 1: "fire"},
    )

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == [
        SmokeFireDetection(
            label="fire", confidence=pytest.approx(0.9), x1=10.0, y1=20.0, x2=30.0, y2=40.0
        )
    ]
    assert fake.predict_calls[0]["conf"] == 0.5


def test_detect_returns_empty_when_no_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5)

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == []


def test_detect_returns_empty_for_empty_frame_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5)

    detections = detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
    assert detections == []
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls == []


def test_detect_returns_multiple_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloSmokeFireDetector(weights="smoke_fire.pt", conf=0.5)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    fake.next_result = _FakeResult(
        boxes=_FakeBoxes(
            [
                _FakeBox(0, 0.7, (0.0, 0.0, 10.0, 10.0)),
                _FakeBox(1, 0.95, (5.0, 5.0, 15.0, 15.0)),
            ]
        ),
        names={0: "smoke", 1: "fire"},
    )

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == [
        SmokeFireDetection(
            label="smoke", confidence=pytest.approx(0.7), x1=0.0, y1=0.0, x2=10.0, y2=10.0
        ),
        SmokeFireDetection(
            label="fire", confidence=pytest.approx(0.95), x1=5.0, y1=5.0, x2=15.0, y2=15.0
        ),
    ]
