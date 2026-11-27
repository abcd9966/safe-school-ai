from __future__ import annotations

from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.track_buffer import TrackHistory
from scripts.make_synthetic import (
    crouching_sequence,
    fall_then_immobile_sequence,
    standing_sequence,
    walking_sequence,
)

# configs/default.yaml detectors.fall
TORSO_ANGLE_DEG = 60.0
ASPECT_RATIO = 1.0
HIP_DROP_SPEED = 1.2
IMMOBILE_SECONDS = 10.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _make_detector() -> FallDetector:
    return FallDetector(
        torso_angle_deg=TORSO_ANGLE_DEG,
        aspect_ratio=ASPECT_RATIO,
        hip_drop_speed=HIP_DROP_SPEED,
        immobile_seconds=IMMOBILE_SECONDS,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def _history_from(observations) -> TrackHistory:
    history = TrackHistory(track_id=observations[0].track_id)
    history.observations.extend(observations)
    return history


def _evaluate(observations: list) -> list:
    tracks = {observations[0].track_id: _history_from(observations)}
    now = observations[-1].timestamp
    return _make_detector().evaluate(tracks, camera_id="bahce_1", now=now)


def test_fall_then_immobile_produces_both_candidates() -> None:
    observations = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )
    candidates = _evaluate(observations)

    types = [c.event_type for c in candidates]
    assert EventType.FALL in types
    assert EventType.IMMOBILE in types


def test_fall_without_enough_immobile_time_only_produces_fall() -> None:
    observations = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=2.0
    )
    candidates = _evaluate(observations)

    types = [c.event_type for c in candidates]
    assert EventType.FALL in types
    assert EventType.IMMOBILE not in types


def test_standing_does_not_trigger_fall() -> None:
    observations = standing_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_walking_does_not_trigger_fall() -> None:
    observations = walking_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_crouching_does_not_trigger_fall() -> None:
    """CLAUDE.md ornegi: yere comelen veya oturan kisi FALL uretmemeli."""
    observations = crouching_sequence(duration_s=3.0)
    assert _evaluate(observations) == []


def test_single_observation_is_ignored() -> None:
    observations = standing_sequence(duration_s=0.1)[:1]
    assert _evaluate(observations) == []
