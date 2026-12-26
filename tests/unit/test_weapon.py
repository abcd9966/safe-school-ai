from __future__ import annotations

import numpy as np

from safeschool.alerts.models import EventType, Severity
from safeschool.analysis.detectors.weapon import WeaponDetector
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from safeschool.vision.weapon_detector import WeaponDetection

FRAME = np.zeros((200, 200, 3), dtype=np.uint8)
MIN_CONF = 0.3


def _make_observation(
    track_id: int | None,
    left_wrist: tuple[float, float, float] = (80.0, 80.0, 0.9),
    right_wrist: tuple[float, float, float] = (120.0, 80.0, 0.9),
) -> PersonObservation:
    kps = [Keypoint(0.0, 0.0, 0.0) for _ in COCO_KEYPOINT_NAMES]
    kps[COCO_KEYPOINT_NAMES.index("left_wrist")] = Keypoint(*left_wrist)
    kps[COCO_KEYPOINT_NAMES.index("right_wrist")] = Keypoint(*right_wrist)
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(x1=50.0, y1=50.0, x2=100.0, y2=150.0),
        keypoints=tuple(kps),
        score=0.9,
        timestamp=0.0,
        frame_index=0,
        frame_width=FRAME.shape[1],
        frame_height=FRAME.shape[0],
    )


class _FakeWeaponDetector:
    """Sahte dedektor: her `detect()` cagrisinda kuyruktan sirayla sonuc
    dondurur; kuyruk tukenirse bos liste doner (tespit yok)."""

    def __init__(self, results: list[list[WeaponDetection]]) -> None:
        self._queue = iter(results)
        self.calls: list[np.ndarray] = []

    def detect(self, crop_image: np.ndarray) -> list[WeaponDetection]:
        self.calls.append(crop_image)
        try:
            return next(self._queue)
        except StopIteration:
            return []


def _make_weapon_detector(
    detector: _FakeWeaponDetector, enabled_cameras: list[str] = ("bahce_1",)
) -> WeaponDetector:
    return WeaponDetector(
        detector=detector,
        crop_size_ratio=0.5,
        keypoint_conf_threshold=MIN_CONF,
        enabled_cameras=enabled_cameras,
    )


def _evaluate(
    detector: WeaponDetector,
    observations: list,
    camera_id: str = "bahce_1",
    now: float = 0.0,
) -> list:
    return detector.evaluate_frame(observations, FRAME, camera_id=camera_id, now=now)


def test_disabled_camera_produces_no_candidates() -> None:
    fake = _FakeWeaponDetector([[WeaponDetection(label="handgun", confidence=0.9)]])
    detector = _make_weapon_detector(fake, enabled_cameras=["baska_kamera"])

    candidates = _evaluate(detector, [_make_observation(1)])
    assert candidates == []
    assert fake.calls == []  # devre disi kamerada el kirpintisi dahi uretilmemeli


def test_detection_on_hand_crop_produces_critical_weapon_candidate() -> None:
    fake = _FakeWeaponDetector([[WeaponDetection(label="handgun", confidence=0.92)], []])
    detector = _make_weapon_detector(fake)

    candidates = _evaluate(detector, [_make_observation(1)], now=5.0)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type == EventType.WEAPON
    assert candidate.severity == Severity.CRITICAL
    assert candidate.track_ids == (1,)
    assert candidate.score == 0.92
    assert candidate.details["label"] == "handgun"
    assert candidate.details["hand_side"] in ("left", "right")
    assert {"crop_x1", "crop_y1", "crop_x2", "crop_y2"} <= candidate.details.keys()
    assert candidate.timestamp == 5.0


def test_no_detection_on_either_hand_produces_no_candidate() -> None:
    fake = _FakeWeaponDetector([[], []])
    detector = _make_weapon_detector(fake)
    candidates = _evaluate(detector, [_make_observation(1)])
    assert candidates == []


def test_unconfident_wrists_skip_detector_entirely() -> None:
    fake = _FakeWeaponDetector([])
    detector = _make_weapon_detector(fake)
    obs = _make_observation(1, left_wrist=(0.0, 0.0, 0.0), right_wrist=(0.0, 0.0, 0.0))

    candidates = _evaluate(detector, [obs])
    assert candidates == []
    assert fake.calls == []


def test_track_id_none_is_skipped() -> None:
    fake = _FakeWeaponDetector([[WeaponDetection(label="knife", confidence=0.8)]])
    detector = _make_weapon_detector(fake)

    candidates = _evaluate(detector, [_make_observation(None)])
    assert candidates == []
    assert fake.calls == []


def test_highest_confidence_detection_is_chosen_across_both_hands() -> None:
    fake = _FakeWeaponDetector(
        [
            [WeaponDetection(label="knife", confidence=0.6)],
            [WeaponDetection(label="handgun", confidence=0.95)],
        ]
    )
    detector = _make_weapon_detector(fake)

    candidates = _evaluate(detector, [_make_observation(1)])

    assert len(candidates) == 1
    assert candidates[0].details["label"] == "handgun"
    assert candidates[0].score == 0.95


def test_multiple_people_only_one_with_weapon() -> None:
    fake = _FakeWeaponDetector(
        [
            [],  # kisi 1 sol el
            [],  # kisi 1 sag el
            [WeaponDetection(label="long_gun", confidence=0.7)],  # kisi 2 sol el
            [],  # kisi 2 sag el
        ]
    )
    detector = _make_weapon_detector(fake)
    observations = [_make_observation(1), _make_observation(2)]

    candidates = _evaluate(detector, observations)

    assert len(candidates) == 1
    assert candidates[0].track_ids == (2,)


def test_crops_smaller_than_min_crop_px_are_not_sent_to_model() -> None:
    # bbox yuksekligi 100 px, crop_size_ratio 0.5 -> 50 px'lik kirpintilar.
    fake = _FakeWeaponDetector([[WeaponDetection(label="handgun", confidence=0.9)]] * 2)
    detector = WeaponDetector(
        detector=fake,
        crop_size_ratio=0.5,
        keypoint_conf_threshold=MIN_CONF,
        enabled_cameras=["bahce_1"],
        min_crop_px=64,
    )

    assert _evaluate(detector, [_make_observation(track_id=1)]) == []
    assert fake.calls == []


def test_crops_at_least_min_crop_px_are_evaluated() -> None:
    fake = _FakeWeaponDetector([[WeaponDetection(label="handgun", confidence=0.9)]])
    detector = WeaponDetector(
        detector=fake,
        crop_size_ratio=0.5,
        keypoint_conf_threshold=MIN_CONF,
        enabled_cameras=["bahce_1"],
        min_crop_px=50,
    )

    candidates = _evaluate(detector, [_make_observation(track_id=1)])

    assert len(candidates) == 1
    assert candidates[0].event_type == EventType.WEAPON
