from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import inference as inference_module
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    PoseDetector,
    observations_from_result,
)


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, ids: np.ndarray | None = None) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.id = ids

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray | None = None) -> None:
        self.xy = xy
        self.conf = conf


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes | None, keypoints: _FakeKeypoints | None) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


def _one_person_result(track_id: int | None = 3) -> _FakeResult:
    boxes = _FakeBoxes(
        xyxy=np.array([[10.0, 20.0, 30.0, 60.0]]),
        conf=np.array([0.91]),
        ids=np.array([track_id]) if track_id is not None else None,
    )
    keypoints = _FakeKeypoints(
        xy=np.zeros((1, 17, 2), dtype=np.float32),
        conf=np.full((1, 17), 0.8, dtype=np.float32),
    )
    return _FakeResult(boxes=boxes, keypoints=keypoints)


def test_observations_from_result_parses_single_person() -> None:
    result = _one_person_result(track_id=3)
    observations = observations_from_result(
        result, timestamp=1.0, frame_index=5, frame_width=64, frame_height=48
    )

    assert len(observations) == 1
    obs = observations[0]
    assert obs.track_id == 3
    assert obs.bbox.x1 == 10.0 and obs.bbox.y2 == 60.0
    assert obs.bbox.width == 20.0
    assert obs.bbox.height == 40.0
    assert len(obs.keypoints) == len(COCO_KEYPOINT_NAMES) == 17
    assert obs.keypoints[0].confidence == pytest.approx(0.8)
    assert obs.score == pytest.approx(0.91)
    assert obs.timestamp == 1.0
    assert obs.frame_index == 5
    assert obs.frame_width == 64
    assert obs.frame_height == 48


def test_observations_from_result_without_track_id_is_none() -> None:
    result = _one_person_result(track_id=None)
    observations = observations_from_result(
        result, timestamp=0.0, frame_index=0, frame_width=64, frame_height=48
    )
    assert observations[0].track_id is None


def test_observations_from_result_missing_keypoint_conf_defaults_to_one() -> None:
    boxes = _FakeBoxes(xyxy=np.array([[0.0, 0.0, 5.0, 5.0]]), conf=np.array([0.5]))
    keypoints = _FakeKeypoints(xy=np.zeros((1, 17, 2), dtype=np.float32), conf=None)
    result = _FakeResult(boxes=boxes, keypoints=keypoints)

    observations = observations_from_result(
        result, timestamp=0.0, frame_index=0, frame_width=64, frame_height=48
    )
    assert all(kp.confidence == 1.0 for kp in observations[0].keypoints)


def test_observations_from_result_no_detections_returns_empty() -> None:
    boxes = _FakeBoxes(xyxy=np.empty((0, 4)), conf=np.empty((0,)))
    keypoints = _FakeKeypoints(xy=np.empty((0, 17, 2)))
    result = _FakeResult(boxes=boxes, keypoints=keypoints)

    assert observations_from_result(
        result, timestamp=0.0, frame_index=0, frame_width=64, frame_height=48
    ) == []


def test_observations_from_result_none_boxes_returns_empty() -> None:
    result = _FakeResult(boxes=None, keypoints=None)
    assert observations_from_result(
        result, timestamp=0.0, frame_index=0, frame_width=64, frame_height=48
    ) == []


class _FakeYOLO:
    """ultralytics.YOLO yerine gecen, agirlik/ag erisimi gerektirmeyen sahte sinif."""

    last_instance: _FakeYOLO | None = None

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.predict_calls: list[dict] = []
        _FakeYOLO.last_instance = self

    def predict(self, images, conf, device, verbose, **precision):  # noqa: ANN001 - test ikizi
        # Ultralytics surumune gore FP16 istegi `quantize=16` veya `half=True` gelir.
        half = precision.get("quantize") == 16 or bool(precision.get("half"))
        self.predict_calls.append(
            {"image": images[0], "conf": conf, "device": device, "verbose": verbose, "half": half}
        )
        return [_one_person_result(track_id=None)]


def test_pose_detector_forwards_conf_and_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)

    detector = PoseDetector(weights="yolo11n-pose.pt", conf=0.4, device="cpu")
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    observations = detector.detect(image, timestamp=2.0, frame_index=1)

    assert len(observations) == 1
    assert observations[0].track_id is None

    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.weights == "yolo11n-pose.pt"
    assert fake.predict_calls[0]["conf"] == 0.4
    assert fake.predict_calls[0]["device"] == "cpu"


def test_pose_detector_auto_device_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_module, "YOLO", _FakeYOLO)

    detector = PoseDetector(weights="yolo11n-pose.pt", conf=0.4, device="auto")
    detector.detect(np.zeros((4, 4, 3), dtype=np.uint8), timestamp=0.0, frame_index=0)

    fake = _FakeYOLO.last_instance
    assert fake is not None
    assert fake.predict_calls[0]["device"] is None
