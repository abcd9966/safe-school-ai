from __future__ import annotations

import pytest

from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)


def _obs(track_id: int | None, timestamp: float) -> PersonObservation:
    kps = tuple(Keypoint(0.0, 0.0, 0.0) for _ in COCO_KEYPOINT_NAMES)
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=20.0),
        keypoints=kps,
        score=0.9,
        timestamp=timestamp,
        frame_index=0,
        frame_width=100,
        frame_height=100,
    )


def test_rejects_non_positive_window() -> None:
    with pytest.raises(ValueError):
        TrackBuffer(window_seconds=0)


def test_update_adds_observation_and_get_returns_history() -> None:
    buffer = TrackBuffer(window_seconds=5.0)
    buffer.update([_obs(1, 0.0)], now=0.0)

    history = buffer.get(1)
    assert history is not None
    assert len(history.observations) == 1
    assert history.last.timestamp == 0.0


def test_observations_without_track_id_are_ignored() -> None:
    buffer = TrackBuffer(window_seconds=5.0)
    buffer.update([_obs(None, 0.0)], now=0.0)
    assert len(buffer) == 0


def test_old_observations_are_trimmed_from_window() -> None:
    buffer = TrackBuffer(window_seconds=3.0)
    buffer.update([_obs(1, 0.0)], now=0.0)
    buffer.update([_obs(1, 1.0)], now=1.0)
    # 0.0 artik pencerenin disinda (3.5-0.0 > 3.0), 1.0 ise icinde (3.5-1.0 <= 3.0)
    buffer.update([_obs(1, 3.5)], now=3.5)

    history = buffer.get(1)
    assert history is not None
    timestamps = [obs.timestamp for obs in history.observations]
    assert 0.0 not in timestamps
    assert timestamps == [1.0, 3.5]


def test_track_removed_after_being_unseen_longer_than_window() -> None:
    buffer = TrackBuffer(window_seconds=2.0)
    buffer.update([_obs(1, 0.0)], now=0.0)
    assert buffer.get(1) is not None

    buffer.update([], now=3.0)  # track 1 gorulmedi, pencere asildi
    assert buffer.get(1) is None
    assert len(buffer) == 0


def test_track_survives_brief_gap_within_window() -> None:
    buffer = TrackBuffer(window_seconds=2.0)
    buffer.update([_obs(1, 0.0)], now=0.0)
    buffer.update([], now=1.0)  # kisa bir kare kaybi, pencere icinde
    assert buffer.get(1) is not None


def test_active_tracks_reflects_current_set() -> None:
    buffer = TrackBuffer(window_seconds=5.0)
    buffer.update([_obs(1, 0.0), _obs(2, 0.0)], now=0.0)
    assert set(buffer.active_tracks().keys()) == {1, 2}
