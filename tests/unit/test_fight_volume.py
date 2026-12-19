from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.fight_volume import VolumeFightDetector
from safeschool.analysis.fight_volume import (
    Region,
    VolumeSpec,
    find_groups,
    flip_volume,
    frames_from_tracks,
    group_region,
    render_volume,
    smoothed_frames,
)
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import FightDetectorConfig
from safeschool.vision.pose_detector import BoundingBox, Keypoint, PersonObservation
from scripts.make_synthetic import calm_pair_sequence, fight_sequence

SPEC = VolumeSpec(time_steps=4, frame_stride=1, size=16)


def _person(cx: float, cy: float, t: float = 0.0, tid: int | None = 1,
            h: float = 100.0) -> PersonObservation:
    kps = tuple(Keypoint(cx, cy - h / 2 + i * h / 17, 0.9) for i in range(17))
    return PersonObservation(
        track_id=tid, bbox=BoundingBox(cx - h / 4, cy - h / 2, cx + h / 4, cy + h / 2),
        keypoints=kps, score=0.9, timestamp=t, frame_index=int(t * 15),
        frame_width=640, frame_height=480,
    )


class _StubClassifier:
    def __init__(self, prob: float) -> None:
        self.spec = SPEC
        self.prob = prob
        self.calls = 0

    def predict(self, volumes: list[np.ndarray]) -> list[float]:
        self.calls += 1
        return [self.prob] * len(volumes)


def _frames_to_buffer_ticks(seqs: dict[int, list[PersonObservation]]):
    by_t: dict[float, list[PersonObservation]] = {}
    for seq in seqs.values():
        for o in seq:
            by_t.setdefault(o.timestamp, []).append(o)
    return [(t, by_t[t]) for t in sorted(by_t)]


def test_find_groups_joins_close_people_and_drops_far_ones() -> None:
    a, b, far = _person(100, 200), _person(150, 200), _person(600, 200)
    groups = find_groups([a, b, far], max_gap=1.2)
    assert len(groups) == 1
    assert set(map(id, groups[0])) == {id(a), id(b)}


def test_render_volume_draws_only_people_inside_region() -> None:
    inside, outside = _person(100, 200), _person(600, 200)
    region = group_region([inside], margin=0.2)
    vol = render_volume([[inside, outside]] * 4, region, SPEC)
    assert vol.shape == (17, 4, 16, 16)
    assert vol.max() > 0.5
    empty = render_volume([[outside]] * 4, region, SPEC)
    assert empty.max() == 0.0


def test_flip_volume_mirrors_and_swaps_left_right_channels() -> None:
    vol = np.zeros((17, 1, 4, 4), dtype=np.float32)
    vol[5, 0, 0, 0] = 1.0  # sol omuz, sol ust kose
    flipped = flip_volume(vol)
    assert flipped[6, 0, 0, 3] == 1.0  # sag omuz, sag ust kose
    assert flipped[5].sum() == 0.0


def test_training_frames_equal_inference_frames() -> None:
    """Egitim verisi (smoothed_frames) ile cikarimdaki TrackBuffer'dan
    kurulan kareler birebir ayni olmali: egitim domaini = cikarim domaini."""
    ticks = _frames_to_buffer_ticks(fight_sequence(duration_s=2.0, fps=15.0))
    buffer = TrackBuffer(window_seconds=10.0, smooth_keypoints=True, min_cutoff=1.0,
                         beta=1.5, min_confidence=0.3)
    for now, obs in ticks:
        buffer.update(obs, now=now)
    inference = frames_from_tracks(buffer.active_tracks())
    training = smoothed_frames(ticks, smooth_keypoints=True, min_cutoff=1.0, beta=1.5,
                               min_confidence=0.3)
    assert [t for t, _ in inference] == [t for t, _ in training]
    for (_, a), (_, b) in zip(inference, training, strict=True):
        key = lambda o: o.track_id  # noqa: E731
        assert [o.keypoints for o in sorted(a, key=key)] == [
            o.keypoints for o in sorted(b, key=key)
        ]


def _run_detector(seqs, prob: float, id_switch: bool = False):
    clf = _StubClassifier(prob)
    det = VolumeFightDetector(classifier=clf, threshold=0.5, eval_interval_s=0.2,
                              confirm_k=2, confirm_n=3, critical_duration_s=5.0)
    buffer = TrackBuffer(window_seconds=10.0, smooth_keypoints=False, min_confidence=0.3)
    first = None
    candidates = []
    for i, (now, obs) in enumerate(_frames_to_buffer_ticks(seqs)):
        if id_switch:  # her 5 karede bir kimlikler degisir (kavgada parcalanma)
            obs = [replace(o, track_id=o.track_id + 100 * (i // 5)) for o in obs]
        buffer.update(obs, now=now)
        out = det.evaluate(buffer.active_tracks(), "cam", now)
        if out and first is None:
            first = now
        candidates += out
    return clf, first, candidates


def test_detector_alarms_when_classifier_is_confident() -> None:
    clf, first, candidates = _run_detector(fight_sequence(duration_s=3.0, fps=15.0), prob=0.9)
    assert clf.calls > 0
    assert first is not None
    assert all(c.event_type == EventType.FIGHT and c.track_ids == () for c in candidates)


def test_detector_stays_quiet_when_classifier_is_not_confident() -> None:
    _, first, _ = _run_detector(calm_pair_sequence(duration_s=3.0, fps=15.0), prob=0.1)
    assert first is None


def test_detector_survives_track_id_switches() -> None:
    _, first, _ = _run_detector(fight_sequence(duration_s=3.0, fps=15.0), prob=0.9,
                                id_switch=True)
    assert first is not None


def test_region_iou() -> None:
    a = Region(0, 0, 10)
    assert a.iou(Region(0, 0, 10)) == pytest.approx(1.0)
    assert a.iou(Region(20, 20, 10)) == 0.0


def test_volume_mode_requires_weights() -> None:
    base = dict(proximity=0.8, wrist_speed=2.5, min_duration_s=1.5, window_s=3.0)
    with pytest.raises(ValidationError):
        FightDetectorConfig(**base, mode="volume")
    assert FightDetectorConfig(**base, mode="volume", volume_weights="x.pt").mode == "volume"
