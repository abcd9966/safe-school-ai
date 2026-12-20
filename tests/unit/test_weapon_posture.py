"""WEAPON destekleyici durus sinyali: skoru artirir, tek basina alarm uretmez."""

from __future__ import annotations

import numpy as np

from safeschool.analysis.detectors.weapon import WeaponDetector
from safeschool.analysis.weapon_posture import ArmPostureTracker
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from safeschool.vision.weapon_detector import WeaponDetection

FRAME = np.zeros((300, 300, 3), dtype=np.uint8)
BBOX = BoundingBox(x1=100.0, y1=50.0, x2=160.0, y2=250.0)  # yukseklik 200


def _obs(arm: str, jitter: float = 0.0, track_id: int = 1) -> PersonObservation:
    kps = [Keypoint(0.0, 0.0, 0.0) for _ in COCO_KEYPOINT_NAMES]

    def put(name: str, x: float, y: float) -> None:
        kps[COCO_KEYPOINT_NAMES.index(name)] = Keypoint(x, y, 0.9)

    put("right_shoulder", 130.0, 100.0)
    if arm == "extended":  # duz kol, omuzdan ~0.4 x boy uzakta
        put("right_elbow", 170.0, 100.0)
        put("right_wrist", 210.0 + jitter, 100.0)
    else:  # kol asagi bukulu, bilek govdeye yakin
        put("right_elbow", 135.0, 140.0)
        put("right_wrist", 150.0 + jitter, 120.0)
    return PersonObservation(
        track_id=track_id, bbox=BBOX, keypoints=tuple(kps), score=0.9,
        timestamp=0.0, frame_index=0, frame_width=300, frame_height=300,
    )


def _tracker(steady_frames: int = 3) -> ArmPostureTracker:
    return ArmPostureTracker(
        elbow_angle_deg=150, min_reach_ratio=0.3, steady_frames=steady_frames,
        max_wrist_motion_ratio=0.05, stale_after_s=2.0, min_confidence=0.3,
    )


def test_extended_steady_arm_is_detected_after_n_frames() -> None:
    tracker = _tracker()
    for i in range(3):
        assert not tracker.is_extended_and_steady(1, "right")
        tracker.update([_obs("extended")], now=float(i) * 0.1)
    assert tracker.is_extended_and_steady(1, "right")


def test_bent_or_moving_arm_is_not_supported() -> None:
    bent = _tracker()
    moving = _tracker()
    for i in range(5):
        bent.update([_obs("bent")], now=i * 0.1)
        moving.update([_obs("extended", jitter=i * 15.0)], now=i * 0.1)
    assert not bent.is_extended_and_steady(1, "right")
    assert not moving.is_extended_and_steady(1, "right")


def test_stale_tracks_are_forgotten() -> None:
    tracker = _tracker()
    for i in range(3):
        tracker.update([_obs("extended")], now=i * 0.1)
    tracker.update([], now=10.0)
    assert not tracker.is_extended_and_steady(1, "right")


class _Fake:
    def __init__(self, detections: list[WeaponDetection]) -> None:
        self._detections = detections

    def detect(self, crop_image: np.ndarray) -> list[WeaponDetection]:
        return list(self._detections)


def _weapon(detections: list[WeaponDetection]) -> WeaponDetector:
    return WeaponDetector(
        detector=_Fake(detections), crop_size_ratio=0.5, keypoint_conf_threshold=0.3,
        enabled_cameras=["kapi"], posture=_tracker(), posture_score_boost=0.1,
    )


def test_posture_boosts_existing_detection_score() -> None:
    detector = _weapon([WeaponDetection(label="handgun", confidence=0.6)])
    candidates = []
    for i in range(3):
        candidates = detector.evaluate_frame([_obs("extended")], FRAME, "kapi", now=i * 0.1)
    assert candidates[0].score == 0.7
    assert candidates[0].details["arm_extended"] is True
    assert candidates[0].details["detector_confidence"] == 0.6


def test_posture_alone_never_creates_candidate() -> None:
    detector = _weapon([])
    for i in range(10):
        assert detector.evaluate_frame([_obs("extended")], FRAME, "kapi", now=i * 0.1) == []


def test_no_boost_without_posture() -> None:
    detector = _weapon([WeaponDetection(label="knife", confidence=0.6)])
    for i in range(3):
        candidates = detector.evaluate_frame([_obs("bent")], FRAME, "kapi", now=i * 0.1)
    assert candidates[0].score == 0.6
    assert candidates[0].details["arm_extended"] is False
