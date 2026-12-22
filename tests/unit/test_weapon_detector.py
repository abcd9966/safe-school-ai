from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import inference as inference_module
from safeschool.vision.weapon_detector import WeaponDetection, YoloWeaponDetector


class _FakeBox:
    def __init__(self, cls_id: int, conf: float) -> None:
        self.cls = [cls_id]
        self.conf = [conf]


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


def test_detect_returns_detections_from_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    fake.next_result = _FakeResult(
        boxes=_FakeBoxes([_FakeBox(0, 0.9)]),
        names={0: "handgun", 1: "knife"},
    )

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == [WeaponDetection(label="handgun", confidence=pytest.approx(0.9))]
    assert fake.predict_calls[0]["conf"] == 0.5


def test_detect_forwards_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5, device="cuda")

    detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] == "cuda"


def test_detect_auto_device_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5, device="auto")

    detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] is None


def test_detect_returns_empty_when_no_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5)

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == []


def test_detect_returns_empty_for_empty_crop_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5)

    detections = detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
    assert detections == []
    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls == []


def test_detect_returns_multiple_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)
    detector = YoloWeaponDetector(weights="weapon.pt", conf=0.5)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    fake.next_result = _FakeResult(
        boxes=_FakeBoxes([_FakeBox(2, 0.7), _FakeBox(0, 0.95)]),
        names={0: "handgun", 1: "knife", 2: "long_gun"},
    )

    detections = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
    assert detections == [
        WeaponDetection(label="long_gun", confidence=pytest.approx(0.7)),
        WeaponDetection(label="handgun", confidence=pytest.approx(0.95)),
    ]
