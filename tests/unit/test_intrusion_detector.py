from __future__ import annotations

from datetime import datetime

from safeschool.analysis.detectors.intrusion import IntrusionDetector, is_time_in_range
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.config import ZoneConfig
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)

FRAME_SIZE = 100
ZONE_SQUARE = ZoneConfig(
    name="cati_merdiveni",
    camera_id="bahce_1",
    polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
    active_hours="always",
)


def _obs(track_id: int, timestamp: float, foot_xy: tuple[float, float]) -> PersonObservation:
    kps = [Keypoint(0.0, 0.0, 0.0) for _ in COCO_KEYPOINT_NAMES]
    ankle_idx = COCO_KEYPOINT_NAMES.index("left_ankle")
    kps[ankle_idx] = Keypoint(foot_xy[0], foot_xy[1], 0.9)
    kps[COCO_KEYPOINT_NAMES.index("right_ankle")] = Keypoint(foot_xy[0], foot_xy[1], 0.9)
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(x1=foot_xy[0] - 5, y1=foot_xy[1] - 20, x2=foot_xy[0] + 5, y2=foot_xy[1]),
        keypoints=tuple(kps),
        score=0.9,
        timestamp=timestamp,
        frame_index=0,
        frame_width=FRAME_SIZE,
        frame_height=FRAME_SIZE,
    )


def _history(observations: list[PersonObservation]) -> TrackHistory:
    history = TrackHistory(track_id=observations[0].track_id)
    history.observations.extend(observations)
    return history


INSIDE_POINT = (30.0, 30.0)  # normalize (0.3, 0.3) -> ZONE_SQUARE icinde
OUTSIDE_POINT = (80.0, 80.0)  # normalize (0.8, 0.8) -> ZONE_SQUARE disinda


def test_intrusion_triggers_after_min_dwell() -> None:
    detector = IntrusionDetector(zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [_obs(1, t, INSIDE_POINT) for t in (0.0, 1.0, 2.0, 2.5)]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=2.5)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type.value == "INTRUSION"
    assert candidate.zone_name == "cati_merdiveni"
    assert candidate.track_ids == (1,)


def test_intrusion_does_not_trigger_before_min_dwell() -> None:
    detector = IntrusionDetector(zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [_obs(1, t, INSIDE_POINT) for t in (0.0, 0.5, 1.0)]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=1.0)
    assert candidates == []


def test_intrusion_does_not_trigger_outside_polygon() -> None:
    detector = IntrusionDetector(zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [_obs(1, t, OUTSIDE_POINT) for t in (0.0, 1.0, 2.0, 3.0)]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=3.0)
    assert candidates == []


def test_intrusion_resets_dwell_when_person_exits_and_reenters() -> None:
    detector = IntrusionDetector(zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [
        _obs(1, 0.0, INSIDE_POINT),
        _obs(1, 1.0, INSIDE_POINT),
        _obs(1, 1.5, OUTSIDE_POINT),  # kisaca disari cikti, sayac sifirlanir
        _obs(1, 2.0, INSIDE_POINT),
        _obs(1, 2.5, INSIDE_POINT),
    ]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=2.5)
    assert candidates == []  # 2.0 -> 2.5 arasi yalnizca 0.5s


def test_intrusion_ignored_for_other_camera() -> None:
    detector = IntrusionDetector(zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [_obs(1, t, INSIDE_POINT) for t in (0.0, 1.0, 2.0, 2.5)]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="baska_kamera", now=2.5)
    assert candidates == []


def test_intrusion_ignored_when_zone_inactive_hours() -> None:
    night_zone = ZoneConfig(
        name="gece_bolgesi",
        camera_id="bahce_1",
        polygon=ZONE_SQUARE.polygon,
        active_hours="22:00-06:00",
    )
    detector = IntrusionDetector(zones=[night_zone], min_dwell_s=2.0, keypoint_conf_threshold=0.3)
    observations = [_obs(1, t, INSIDE_POINT) for t in (0.0, 1.0, 2.0, 2.5)]
    tracks = {1: _history(observations)}

    noon = datetime(2026, 1, 1, 12, 0, 0).timestamp()
    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=noon)
    assert candidates == []


def test_is_time_in_range_always() -> None:
    assert is_time_in_range(datetime(2026, 1, 1, 3, 0), "always") is True


def test_is_time_in_range_simple_range() -> None:
    assert is_time_in_range(datetime(2026, 1, 1, 10, 0), "08:00-17:00") is True
    assert is_time_in_range(datetime(2026, 1, 1, 20, 0), "08:00-17:00") is False


def test_is_time_in_range_overnight_range() -> None:
    assert is_time_in_range(datetime(2026, 1, 1, 23, 0), "22:00-06:00") is True
    assert is_time_in_range(datetime(2026, 1, 1, 3, 0), "22:00-06:00") is True
    assert is_time_in_range(datetime(2026, 1, 1, 12, 0), "22:00-06:00") is False


def test_intrusion_tolerates_brief_boundary_jitter() -> None:
    detector = IntrusionDetector(
        zones=[ZONE_SQUARE], min_dwell_s=2.0, keypoint_conf_threshold=0.3, max_gap_s=0.3
    )
    observations = [
        _obs(1, 0.0, INSIDE_POINT),
        _obs(1, 1.0, INSIDE_POINT),
        _obs(1, 1.1, OUTSIDE_POINT),  # 0.13s kisa sinir titremesi (<= 0.3s)
        _obs(1, 1.15, INSIDE_POINT),
        _obs(1, 2.5, INSIDE_POINT),
    ]
    tracks = {1: _history(observations)}

    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=2.5)
    assert len(candidates) == 1
    assert candidates[0].details["dwell_s"] == 2.5


def test_is_time_in_range_weekday_and_weekend_schedules() -> None:
    wednesday = datetime(2026, 1, 7, 10, 0)  # Carsamba (weekday=2)
    saturday = datetime(2026, 1, 10, 10, 0)  # Cumartesi (weekday=5)
    wednesday_night = datetime(2026, 1, 7, 21, 0)

    assert is_time_in_range(wednesday, "weekdays 08:00-17:00") is True
    assert is_time_in_range(saturday, "weekdays 08:00-17:00") is False
    assert is_time_in_range(saturday, "weekends") is True
    assert is_time_in_range(wednesday, "weekends") is False
    assert is_time_in_range(saturday, "weekends 09:00-18:00") is True
    assert is_time_in_range(saturday, "off_hours 08:00-17:00") is True
    assert is_time_in_range(wednesday, "off_hours 08:00-17:00") is False
    assert is_time_in_range(wednesday_night, "off_hours 08:00-17:00") is True
