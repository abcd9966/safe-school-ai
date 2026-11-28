from __future__ import annotations

from datetime import datetime, timedelta

from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.panic import PanicDetector
from safeschool.analysis.track_buffer import TrackHistory
from scripts.make_synthetic import (
    convergent_rush_sequence,
    herd_walking_sequence,
    panic_sequence,
)

# configs/default.yaml detectors.panic
REFERENCE_WINDOW_S = 1.0
SPEED_INCREASE_RATIO = 3.0
MIN_PEOPLE = 4
DIVERGENCE_RATIO = 0.6
MIN_REFERENCE_SPEED = 0.05
KEYPOINT_CONF_THRESHOLD = 0.3


def _history_from(observations: list) -> TrackHistory:
    history = TrackHistory(track_id=observations[0].track_id)
    history.observations.extend(observations)
    return history


def _make_detector(
    reference_window_s=REFERENCE_WINDOW_S,
    speed_increase_ratio=SPEED_INCREASE_RATIO,
    min_people=MIN_PEOPLE,
    divergence_ratio=DIVERGENCE_RATIO,
    bell_times=(),
    bell_time_speed_multiplier=2.0,
):
    return PanicDetector(
        reference_window_s=reference_window_s,
        speed_increase_ratio=speed_increase_ratio,
        min_people=min_people,
        divergence_ratio=divergence_ratio,
        min_reference_speed=MIN_REFERENCE_SPEED,
        bell_times=list(bell_times),
        bell_time_speed_multiplier=bell_time_speed_multiplier,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def _evaluate(detector: PanicDetector, sequences: dict, camera_id: str = "bahce_1", now=None):
    tracks = {track_id: _history_from(obs) for track_id, obs in sequences.items()}
    if now is None:
        now = max(history.last.timestamp for history in tracks.values())
    return detector.evaluate(tracks, camera_id=camera_id, now=now)


def test_sudden_outward_scatter_triggers() -> None:
    sequences = panic_sequence()
    candidates = _evaluate(_make_detector(), sequences)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type == EventType.PANIC
    assert set(candidate.track_ids) == set(sequences.keys())


def test_constant_speed_herd_walking_does_not_trigger() -> None:
    """Herkes bastan sona ayni hizda yuruyor: ani artis yok -> PANIC uretmemeli."""
    sequences = herd_walking_sequence()
    candidates = _evaluate(_make_detector(), sequences)
    assert candidates == []


def test_convergent_rush_to_single_point_does_not_trigger() -> None:
    """CLAUDE.md: sadece hiz artisi yeterli degil, disa dogru acilma da gerekir.
    Ayni kapiya hep beraber kosusma (yakinlasma) PANIC uretmemeli."""
    sequences = convergent_rush_sequence()
    candidates = _evaluate(_make_detector(), sequences)
    assert candidates == []


def test_too_few_people_does_not_trigger() -> None:
    sequences = panic_sequence(n_people=3)
    candidates = _evaluate(_make_detector(min_people=4), sequences)
    assert candidates == []


def test_bell_time_raises_threshold_and_suppresses_normal_scatter() -> None:
    """CLAUDE.md: zil saatlerinde esik yukseltilir; ayni senaryo zil
    saati disindaki PANIC esigini karsilasa da zil saatinde (yuksek
    carpanla) tetiklenmeyebilir."""
    sequences = panic_sequence(panic_speed_px_s=30.0)
    now = max(obs[-1].timestamp for obs in sequences.values())
    now_dt = datetime.fromtimestamp(now)
    window_start = (now_dt - timedelta(minutes=1)).strftime("%H:%M")
    window_end = (now_dt + timedelta(minutes=1)).strftime("%H:%M")
    bell_window = f"{window_start}-{window_end}"

    without_bell = _evaluate(_make_detector(bell_times=()), sequences, now=now)
    assert len(without_bell) == 1

    with_bell = _evaluate(
        _make_detector(bell_times=(bell_window,), bell_time_speed_multiplier=1000.0),
        sequences,
        now=now,
    )
    assert with_bell == []


def test_insufficient_track_history_does_not_trigger() -> None:
    # reference_window_s=1.0 -> "once" penceresi en az 1s gerektirir;
    # burada toplam gecmis yalnizca ~0.6s.
    sequences = panic_sequence(calm_s=0.3, panic_s=0.3)
    candidates = _evaluate(_make_detector(), sequences)
    assert candidates == []
