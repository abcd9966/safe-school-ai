from __future__ import annotations

from safeschool.analysis.detectors.crowd import CrowdDetector
from safeschool.analysis.track_buffer import TrackHistory
from scripts.make_synthetic import crowd_sequence, scattered_sequence

# configs/default.yaml detectors.crowd
MIN_PEOPLE = 8
RADIUS = 1.5
RISE_WINDOW_S = 10.0
KEYPOINT_CONF_THRESHOLD = 0.3


def _tracks_from(sequences: dict[int, list]) -> dict[int, TrackHistory]:
    tracks = {}
    for track_id, obs_list in sequences.items():
        history = TrackHistory(track_id=track_id)
        history.observations.extend(obs_list)
        tracks[track_id] = history
    return tracks


def test_sudden_gathering_triggers_crowd() -> None:
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=3.0, gather_s=1.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    candidates = detector.evaluate(tracks, camera_id="bahce_1", now=now)

    assert len(candidates) == 1
    assert candidates[0].event_type.value == "CROWD"
    assert len(candidates[0].track_ids) == MIN_PEOPLE


def test_crowd_candidate_repeats_across_ticks_then_stops() -> None:
    """alerts/manager.py'nin (Faz 4) k-of-n dogrulamasi icin, aday tek bir
    anlik 'darbe' degil, yukselis pencereden cikana kadar her degerlendirmede
    tekrar uretilmeli."""
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=3.0, gather_s=1.0)
    tracks = _tracks_from(sequences)
    end = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=2.0,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )

    just_after_rise = detector.evaluate(tracks, camera_id="bahce_1", now=end)
    assert len(just_after_rise) == 1

    still_within_window = detector.evaluate(tracks, camera_id="bahce_1", now=end + 1.0)
    assert len(still_within_window) == 1

    after_window_passed = detector.evaluate(tracks, camera_id="bahce_1", now=end + 3.0)
    assert after_window_passed == []


def test_scattered_people_never_trigger_crowd() -> None:
    sequences = scattered_sequence(n_people=8, fps=15.0, duration_s=4.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_sustained_crowd_does_not_retrigger() -> None:
    # Hem 'now' hem 'now - rise_window_s' zaten toplanmis durumda ->
    # ani bir artis yok, tekrar tetiklenmemeli.
    sequences = crowd_sequence(n_people=8, fps=15.0, scattered_s=0.2, gather_s=3.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=0.5,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []


def test_too_few_people_never_trigger_crowd() -> None:
    sequences = crowd_sequence(n_people=3, fps=15.0, scattered_s=3.0, gather_s=1.0)
    tracks = _tracks_from(sequences)
    now = max(obs_list[-1].timestamp for obs_list in sequences.values())

    detector = CrowdDetector(
        min_people=MIN_PEOPLE,
        radius=RADIUS,
        rise_window_s=RISE_WINDOW_S,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )
    assert detector.evaluate(tracks, camera_id="bahce_1", now=now) == []
