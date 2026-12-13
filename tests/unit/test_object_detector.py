from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import object_detector as object_detector_module
from safeschool.vision.object_detector import ObjectDetection, YoloObjectDetector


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

    def predict(self, image, conf, device, verbose):  # noqa: ANN001 - test ikizi
        self.predict_calls.append(
            {"image": image, "conf": conf, "device": device, "verbose": verbose}
        )
        return [self.next_result]


def test_detect_forwards_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_detector_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4, device="cuda")

    detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] == "cuda"


def test_detect_auto_device_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_detector_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4, device="auto")

    detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] is None


def test_detect_returns_detections_with_bbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_detector_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    fake.next_result = _FakeResult(
        boxes=_FakeBoxes([_FakeBox(2, 0.9, (10.0, 20.0, 50.0, 80.0))]),
        names={2: "car"},
    )

    detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert detections == [
        ObjectDetection(
            label="car", confidence=pytest.approx(0.9), x1=10.0, y1=20.0, x2=50.0, y2=80.0
        )
    ]
    assert fake.predict_calls[0]["conf"] == 0.4


def test_bottom_center_is_midpoint_of_bottom_edge() -> None:
    detection = ObjectDetection(label="car", confidence=0.9, x1=10.0, y1=20.0, x2=50.0, y2=80.0)
    assert detection.bottom_center == (30.0, 80.0)


def test_detect_returns_empty_when_no_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_detector_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4)
    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []


def test_detect_returns_empty_for_empty_image_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(object_detector_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4)

    assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls == []
