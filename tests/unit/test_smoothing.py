from __future__ import annotations

import statistics

from safeschool.analysis.smoothing import KeypointSmoother, OneEuroFilter1D
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)


def _obs(
    track_id: int,
    timestamp: float,
    x: float,
    y: float,
    conf: float = 0.9,
    height: float = 200.0,
) -> PersonObservation:
    kps = tuple(Keypoint(x, y, conf) for _ in COCO_KEYPOINT_NAMES)
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(x1=x - 30.0, y1=y - height, x2=x + 30.0, y2=y),
        keypoints=kps,
        score=0.9,
        timestamp=timestamp,
        frame_index=0,
        frame_width=640,
        frame_height=480,
    )


def test_first_sample_passes_through_unchanged() -> None:
    filt = OneEuroFilter1D(min_cutoff=1.0, beta=1.5)
    assert filt.filter(123.45, timestamp=0.0, scale=200.0) == 123.45


def test_stationary_jitter_is_attenuated() -> None:
    filt = OneEuroFilter1D(min_cutoff=1.0, beta=1.5)
    raw = [100.0 + (5.0 if i % 2 == 0 else -5.0) for i in range(40)]
    filtered = [filt.filter(val, timestamp=i / 15.0, scale=200.0) for i, val in enumerate(raw)]

    raw_std = statistics.stdev(raw[10:])
    filtered_std = statistics.stdev(filtered[10:])
    assert filtered_std < raw_std * 0.5


def test_fast_motion_tracks_with_low_lag() -> None:
    filt = OneEuroFilter1D(min_cutoff=1.0, beta=1.5)
    # 0.5s durgun sonra hizli yukselis: kesme frekansi yukselmeli ve yakalamali
    for i in range(8):
        filt.filter(100.0, timestamp=i / 15.0, scale=200.0)

    out = 100.0
    for step in range(1, 6):
        target = 100.0 + step * 30.0  # toplam +150px
        out = filt.filter(target, timestamp=(8 + step - 1) / 15.0, scale=200.0)
    assert abs(out - 250.0) < 25.0


def test_low_confidence_resets_smoother_without_pulling_to_zero() -> None:
    smoother = KeypointSmoother(min_cutoff=1.0, beta=1.5, min_confidence=0.3)
    smoother.smooth(_obs(1, 0.0, 200.0, 300.0, conf=0.9))

    low = smoother.smooth(_obs(1, 1 / 15.0, 0.0, 0.0, conf=0.1))
    assert (low.keypoints[0].x, low.keypoints[0].y) == (0.0, 0.0)

    recovered = smoother.smooth(_obs(1, 2 / 15.0, 210.0, 305.0, conf=0.9))
    assert (recovered.keypoints[0].x, recovered.keypoints[0].y) == (210.0, 305.0)


def test_large_time_gap_resets_filter() -> None:
    filt = OneEuroFilter1D(min_cutoff=1.0, beta=1.5, max_gap_s=1.0)
    filt.filter(100.0, timestamp=0.0, scale=200.0)
    # 2.5s > max_gap_s -> yeni konum dogrudan kabul edilir
    assert filt.filter(450.0, timestamp=2.5, scale=200.0) == 450.0


def test_track_buffer_smooths_keypoints_and_cleans_up_expired_tracks() -> None:
    buffer = TrackBuffer(window_seconds=2.0, smooth_keypoints=True)
    buffer.update([_obs(1, 0.0, 100.0, 200.0)], now=0.0)
    buffer.update([_obs(1, 0.1, 110.0, 200.0)], now=0.1)

    history = buffer.get(1)
    assert history is not None
    # Ikinci karedeki yumusatilmis x ham 110.0'dan kucuk ve 100.0'dan buyuk olmali
    assert 100.0 < history.last.keypoints[0].x < 110.0
    assert 1 in buffer._smoothers

    buffer.update([], now=5.0)
    assert 1 not in buffer._smoothers
