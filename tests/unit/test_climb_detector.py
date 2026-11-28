from __future__ import annotations

from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.climb import ClimbDetector
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.config import ZoneConfig
from scripts.make_synthetic import climbing_sequence, standing_sequence

# configs/default.yaml detectors.climb
MIN_DURATION_S = 1.0
MIN_RISE_RATIO = 0.5
KEYPOINT_CONF_THRESHOLD = 0.3

# climbing_sequence varsayilanlariyla, baslangic (foot_y=300) ve bitis
# (foot_y=300-80*duration) ayak konumlarinin ikisini de kapsayan genis bir
# bolge (640x480 kare icinde, normalize).
FENCE_ZONE = ZoneConfig(
    name="cit_hatti",
    camera_id="bahce_1",
    polygon=[(0.2, 0.1), (0.8, 0.1), (0.8, 0.8), (0.2, 0.8)],
    active_hours="always",
)


def _history_from(observations: list) -> TrackHistory:
    history = TrackHistory(track_id=observations[0].track_id)
    history.observations.extend(observations)
    return history


def _make_detector(
    zones=(FENCE_ZONE,), min_duration_s=MIN_DURATION_S, min_rise_ratio=MIN_RISE_RATIO
):
    return ClimbDetector(
        zones=zones,
        min_duration_s=min_duration_s,
        min_rise_ratio=min_rise_ratio,
        keypoint_conf_threshold=KEYPOINT_CONF_THRESHOLD,
    )


def _evaluate(detector: ClimbDetector, observations: list, camera_id: str = "bahce_1"):
    tracks = {observations[0].track_id: _history_from(observations)}
    now = observations[-1].timestamp
    return detector.evaluate(tracks, camera_id=camera_id, now=now)


def test_climbing_in_zone_triggers() -> None:
    observations = climbing_sequence(duration_s=1.5, rise_px_s=120.0)
    candidates = _evaluate(_make_detector(), observations)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type == EventType.CLIMB
    assert candidate.zone_name == "cit_hatti"
    assert candidate.track_ids == (1,)


def test_reaching_for_ball_does_not_trigger() -> None:
    """CLAUDE.md: topu almak icin cite uzanma (bilekler yukarida, yukselme yok) CLIMB uretmemeli."""
    observations = climbing_sequence(duration_s=2.0, rise_px_s=0.0)
    candidates = _evaluate(_make_detector(), observations)
    assert candidates == []


def test_standing_does_not_trigger() -> None:
    observations = standing_sequence(duration_s=2.0)
    candidates = _evaluate(_make_detector(), observations)
    assert candidates == []


def test_climbing_outside_zone_does_not_trigger() -> None:
    far_zone = ZoneConfig(
        name="baska_yer",
        camera_id="bahce_1",
        polygon=[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)],
        active_hours="always",
    )
    observations = climbing_sequence(duration_s=2.0, rise_px_s=80.0)
    candidates = _evaluate(_make_detector(zones=[far_zone]), observations)
    assert candidates == []


def test_no_zones_for_camera_does_not_trigger() -> None:
    observations = climbing_sequence(duration_s=2.0, rise_px_s=80.0)
    candidates = _evaluate(_make_detector(zones=()), observations)
    assert candidates == []


def test_rise_below_threshold_does_not_trigger() -> None:
    # min_rise_ratio=0.5, bbox yuksekligi ~200px -> esik ~100px. Kucuk bir
    # yukselis (toplam ~20px) esigin altinda kalir.
    observations = climbing_sequence(duration_s=1.0, rise_px_s=20.0)
    candidates = _evaluate(_make_detector(min_rise_ratio=0.5), observations)
    assert candidates == []


def test_insufficient_track_history_does_not_trigger() -> None:
    # min_duration_s=1.0 ama track'in gecmisi yalnizca 0.3s -> yeterli veri yok.
    observations = climbing_sequence(duration_s=0.3, rise_px_s=80.0)
    candidates = _evaluate(_make_detector(min_duration_s=1.0), observations)
    assert candidates == []
