from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import inference as inference_module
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

    def predict(self, images, conf, device, verbose, **precision):  # noqa: ANN001 - test ikizi
        # Ultralytics surumune gore FP16 istegi `quantize=16` veya `half=True` gelir.
        half = precision.get("quantize") == 16 or bool(precision.get("half"))
        self.predict_calls.append(
            {"image": images[0], "conf": conf, "device": device, "verbose": verbose, "half": half}
        )
        return [self.next_result]


def test_detect_forwards_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4, device="cuda")

    detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] == "cuda"


def test_detect_auto_device_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4, device="auto")

    detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] is None


def test_detect_returns_detections_with_bbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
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
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4)
    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []


def test_detect_returns_empty_for_empty_image_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.pt", conf=0.4)

    assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls == []


class _CountingDetector:
    def __init__(self, detections: list[ObjectDetection]) -> None:
        self.calls = 0
        self._detections = detections

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        self.calls += 1
        return list(self._detections)


def _det(label: str, conf: float) -> ObjectDetection:
    return ObjectDetection(label=label, confidence=conf, x1=0, y1=0, x2=10, y2=10)


def test_frame_cache_runs_model_once_per_frame() -> None:
    from safeschool.vision.object_detector import FrameCachedObjectDetector

    inner = _CountingDetector([_det("car", 0.9)])
    cached = FrameCachedObjectDetector(inner)
    frame_a = np.zeros((4, 4, 3), dtype=np.uint8)
    frame_b = np.zeros((4, 4, 3), dtype=np.uint8)

    cached.detect(frame_a)
    cached.detect(frame_a)
    assert inner.calls == 1
    cached.detect(frame_b)
    assert inner.calls == 2


def test_confidence_filter_applies_consumer_threshold() -> None:
    from safeschool.vision.object_detector import ConfidenceFilteredDetector

    inner = _CountingDetector([_det("car", 0.3), _det("backpack", 0.6)])
    filtered = ConfidenceFilteredDetector(inner, conf=0.5)
    assert [d.label for d in filtered.detect(np.zeros((4, 4, 3)))] == ["backpack"]


def test_pipeline_shares_one_yolo_for_vehicle_and_unattended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from safeschool import pipeline as pipeline_module
    from safeschool.config import load_config

    created: list[tuple[str, float]] = []

    class _FakeYoloObjectDetector:
        def __init__(
            self, weights: str, conf: float, device: str, half: bool = False, predictor=None  # noqa: ANN001
        ) -> None:
            created.append((weights, conf))

        def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
            return []

    monkeypatch.setattr(pipeline_module, "YoloObjectDetector", _FakeYoloObjectDetector)
    config = load_config("configs/default.yaml")
    camera_id = config.zones[0].camera_id

    vehicle, unattended = pipeline_module.build_object_detectors(config, camera_id)

    assert vehicle is not None and unattended is not None
    assert len(created) == 1
    assert created[0][1] == min(config.detectors.vehicle.conf, config.detectors.unattended.conf)


def test_pipeline_builds_no_object_model_without_zones() -> None:
    from safeschool import pipeline as pipeline_module
    from safeschool.config import load_config

    config = load_config("configs/default.yaml")
    assert pipeline_module.build_object_detectors(config, "kamera_yok") == (None, None)


def test_half_precision_flag_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloObjectDetector(weights="yolo11n.onnx", conf=0.4, device="cuda", half=True)
    detector.detect(np.zeros((4, 4, 3), dtype=np.uint8))
    assert _FakeYOLO.last_instance is not None
    assert _FakeYOLO.last_instance.weights == "yolo11n.onnx"
    assert _FakeYOLO.last_instance.predict_calls[-1]["half"] is True
