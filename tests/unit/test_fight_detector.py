from __future__ import annotations

from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.track_buffer import TrackHistory
from scripts.make_synthetic import calm_pair_sequence, fight_sequence

# configs/default.yaml detectors.fight
PROXIMITY = 0.8
WRIST_SPEED = 2.5
MIN_DURATION_S = 1.5
WINDOW_S = 3.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _tracks_from(sequences: dict[int, list]) -> dict[int, TrackHistory]:
    tracks = {}
    for track_id, obs_list in sequences.items():
        history = TrackHistory(track_id=track_id)
        history.observations.extend(obs_list)
        tracks[track_id] = history
    return tracks


def _make_detector() -> FightDetector:
    return FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=MIN_DURATION_S,
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def test_close_fast_wrists_sustained_triggers_fight() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    candidates = _make_detector().evaluate(tracks, camera_id="bahce_1", now=now)

    assert len(candidates) == 1
    assert candidates[0].event_type.value == "FIGHT"
    assert set(candidates[0].track_ids) == set(sequences.keys())


def test_calm_close_pair_does_not_trigger_fight() -> None:
    """Yakin mesafede ama sakin (sohbet/oyun benzeri) -> FIGHT uretmemeli."""
    sequences = calm_pair_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    assert _make_detector().evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_brief_fast_wrist_burst_below_min_duration_does_not_trigger() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = FightDetector(
        proximity=PROXIMITY,
        wrist_speed=WRIST_SPEED,
        min_duration_s=10.0,  # mevcut sentetik surenin cok uzerinde
        window_s=WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_far_apart_fast_wrists_do_not_trigger() -> None:
    sequences = fight_sequence(duration_s=2.0, fps=15.0, separation=5.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    assert _make_detector().evaluate(tracks, camera_id="bahce_1", now=now) == []
