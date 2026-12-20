from __future__ import annotations

import numpy as np
import pytest

from safeschool.vision import tracker as tracker_module
from safeschool.vision.tracker import PoseTracker


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, ids: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.id = ids

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray) -> None:
        self.xy = xy
        self.conf = None


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes, keypoints: _FakeKeypoints) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


def _result_with_track_id(track_id: int) -> _FakeResult:
    boxes = _FakeBoxes(
        xyxy=np.array([[0.0, 0.0, 10.0, 10.0]]),
        conf=np.array([0.7]),
        ids=np.array([track_id]),
    )
    keypoints = _FakeKeypoints(xy=np.zeros((1, 17, 2), dtype=np.float32))
    return _FakeResult(boxes=boxes, keypoints=keypoints)


class _FakeYOLO:
    last_instance: _FakeYOLO | None = None

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.track_calls: list[dict] = []
        self._next_track_id = 1
        _FakeYOLO.last_instance = self

    def track(self, image, conf, device, persist, tracker, verbose, half=False):  # noqa: ANN001
        self.track_calls.append(
            {
                "image": image,
                "conf": conf,
                "device": device,
                "persist": persist,
                "tracker": tracker,
                "verbose": verbose,
            }
        )
        result = _result_with_track_id(self._next_track_id)
        return [result]


def test_pose_tracker_uses_bytetrack_with_persist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracker_module, "YOLO", _FakeYOLO)

    pose_tracker = PoseTracker(weights="yolo11n-pose.pt", conf=0.4, device="cpu")
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    observations = pose_tracker.track(image, timestamp=0.0, frame_index=0)

    assert len(observations) == 1
    assert observations[0].track_id == 1

    fake = _FakeYOLO.last_instance
    assert fake is not None
    call = fake.track_calls[0]
    assert call["persist"] is True
    assert call["tracker"] == "bytetrack.yaml"
    assert call["conf"] == 0.4
    assert call["device"] == "cpu"


def test_pose_tracker_track_id_persists_across_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracker_module, "YOLO", _FakeYOLO)

    pose_tracker = PoseTracker(weights="yolo11n-pose.pt", conf=0.4, device="auto")
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    # Her cagrida ayni sahte track id'yi dondurerek ayni model nesnesinin
    # (persist=True) iki kare arasinda yeniden kullanildigini dogrular.
    first = pose_tracker.track(image, timestamp=0.0, frame_index=0)
    second = pose_tracker.track(image, timestamp=1.0, frame_index=1)

    assert first[0].track_id == second[0].track_id
