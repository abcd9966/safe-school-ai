from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import EventType, Severity
from safeschool.analysis.detectors.crowd import CrowdDetector
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.detectors.panic import PanicDetector
from safeschool.analysis.detectors.smoke_fire import SmokeFireDetector
from safeschool.analysis.detectors.unattended import UnattendedDetector
from safeschool.analysis.detectors.vehicle import VehicleDetector
from safeschool.analysis.detectors.weapon import WeaponDetector
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import ZoneConfig, load_config
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import Pipeline, build_detectors
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository
from safeschool.vision.object_detector import ObjectDetection
from safeschool.vision.smoke_fire_detector import SmokeFireDetection
from safeschool.vision.weapon_detector import WeaponDetection
from scripts.make_synthetic import fall_then_immobile_sequence, panic_sequence, standing_sequence


class _FakeVideoSource:
    """Sahte video kaynagi: gercek kamera/kod yerine onceden hesaplanmis
    Frame'leri sirayla dondurur."""

    def __init__(self, frames: list[Frame]) -> None:
        self._frames = iter(frames)
        self.ended = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read(self, timeout: float = 1.0) -> Frame | None:
        try:
            return next(self._frames)
        except StopIteration:
            self.ended = True
            return None


class _FakeTracker:
    """Sahte PoseTracker: gercek model yerine onceden hesaplanmis
    PersonObservation'lari kare indeksine gore dondurur."""

    def __init__(self, by_frame_index: dict) -> None:
        self._by_frame_index = by_frame_index

    def track(self, image, timestamp, frame_index):
        return self._by_frame_index.get(frame_index, [])


def _build_pipeline(tmp_path: Path, observations: list) -> Pipeline:
    frames = [
        Frame(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            timestamp=obs.timestamp,
            index=obs.frame_index,
        )
        for obs in observations
    ]
    by_frame_index = {obs.frame_index: [obs] for obs in observations}

    detector = FallDetector(
        torso_angle_deg=60.0,
        aspect_ratio=1.0,
        hip_drop_speed=1.2,
        immobile_seconds=10.0,
        keypoint_conf_threshold=0.3,
    )
    return Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[detector],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
    )


def _fall_observations() -> list:
    return fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )


def test_pipeline_writes_fall_and_immobile_events_to_db(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, _fall_observations())

    new_events = pipeline.run()

    types = {e.event_type for e in new_events}
    assert EventType.FALL in types
    assert EventType.IMMOBILE in types

    stored = pipeline.repository.list_events(camera_id="bahce_1")
    assert len(stored) == len(new_events)


def test_pipeline_tracks_frame_timing_and_count(tmp_path: Path) -> None:
    observations = _fall_observations()
    pipeline = _build_pipeline(tmp_path, observations)

    pipeline.run()

    assert pipeline.frames_processed == len(observations)
    assert pipeline.first_frame_timestamp == observations[0].timestamp
    assert pipeline.last_frame_timestamp == observations[-1].timestamp


def test_pipeline_saves_raw_snapshot_for_each_event(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, _fall_observations())

    new_events = pipeline.run()

    saved_files = list((tmp_path / "snapshots").glob("*.jpg"))
    assert len(saved_files) == len(new_events)
    assert len(new_events) > 0


def test_pipeline_run_respects_max_frames(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, _fall_observations())
    new_events = pipeline.run(max_frames=3)
    # Sadece 3 kare (hala ayakta durma asamasinda) -> hicbir esik gecilmez.
    assert new_events == []


class _FakeWeaponDetector:
    """Her kirpintida 'silah var' donen sahte dedektor (model agirligi gerekmez)."""

    def detect(self, crop_image):  # noqa: ANN001 - test ikizi
        return [WeaponDetection(label="handgun", confidence=0.88)]


def test_pipeline_detects_weapon_and_writes_critical_event(tmp_path: Path) -> None:
    observations = standing_sequence(duration_s=1.0)  # ayakta durma, FALL vb. tetiklemez
    # make_synthetic varsayilan kare boyutuyla (640x480) eslesen bir goruntu:
    # el kirpintisi, keypoint koordinatlarinin gercek kare icinde kalmasini gerektirir.
    frames = [
        Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=obs.timestamp,
            index=obs.frame_index,
        )
        for obs in observations
    ]
    by_frame_index = {obs.frame_index: [obs] for obs in observations}

    weapon_detector = WeaponDetector(
        detector=_FakeWeaponDetector(),
        crop_size_ratio=0.5,
        keypoint_conf_threshold=0.3,
        enabled_cameras=["bahce_1"],
    )

    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
        weapon_detector=weapon_detector,
    )

    new_events = pipeline.run()

    assert len(new_events) == 1
    event = new_events[0]
    assert event.event_type == EventType.WEAPON
    assert event.severity == Severity.CRITICAL

    stored = pipeline.repository.list_events(camera_id="bahce_1")
    assert len(stored) == 1
    assert stored[0].event_type == "WEAPON"


def test_pipeline_weapon_detector_disabled_by_default(tmp_path: Path) -> None:
    observations = standing_sequence(duration_s=1.0)
    pipeline = _build_pipeline(tmp_path, observations)  # weapon_detector=None (varsayilan)

    new_events = pipeline.run()
    assert new_events == []


class _FakeObjectDetector:
    """Her karede sabit bir araci (bolge icinde) donen sahte dedektor."""

    def detect(self, frame_image):  # noqa: ANN001 - test ikizi
        return [ObjectDetection(label="car", confidence=0.85, x1=20.0, y1=20.0, x2=40.0, y2=30.0)]


def test_pipeline_detects_vehicle_during_school_hours(tmp_path: Path) -> None:
    observations = standing_sequence(duration_s=1.0)
    during_school = datetime(2026, 1, 1, 10, 0).timestamp()
    frames = [
        Frame(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            timestamp=during_school + obs.timestamp,
            index=obs.frame_index,
        )
        for obs in observations
    ]
    by_frame_index = {obs.frame_index: [obs] for obs in observations}

    zone = ZoneConfig(
        name="bahce",
        camera_id="bahce_1",
        polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
        active_hours="always",
    )
    vehicle_detector = VehicleDetector(
        detector=_FakeObjectDetector(), zones=[zone], school_hours="08:00-17:00"
    )

    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
        vehicle_detector=vehicle_detector,
    )

    new_events = pipeline.run()

    assert len(new_events) == 1
    event = new_events[0]
    assert event.event_type == EventType.VEHICLE
    assert event.severity == Severity.WARNING
    assert event.zone_name == "bahce"


def test_pipeline_detects_panic_scatter(tmp_path: Path) -> None:
    sequences = panic_sequence(n_people=4, calm_s=1.5, panic_s=2.0)
    track_a = next(iter(sequences))
    timeline = sequences[track_a]

    frames = [
        Frame(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            timestamp=obs.timestamp,
            index=obs.frame_index,
        )
        for obs in timeline
    ]
    by_frame_index: dict[int, list] = {obs.frame_index: [] for obs in timeline}
    for obs_list in sequences.values():
        for obs in obs_list:
            by_frame_index[obs.frame_index].append(obs)

    detector = PanicDetector(
        reference_window_s=1.0,
        speed_increase_ratio=3.0,
        min_people=4,
        divergence_ratio=0.6,
        min_reference_speed=0.05,
        bell_times=[],
        bell_time_speed_multiplier=2.0,
        keypoint_conf_threshold=0.3,
    )
    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[detector],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
    )

    new_events = pipeline.run()

    assert len(new_events) == 1
    event = new_events[0]
    assert event.event_type == EventType.PANIC
    assert event.severity == Severity.WARNING


class _FakeStationaryObjectDetector:
    """Her karede ayni yerde sabit duran bir sirt cantasi donen sahte dedektor."""

    def detect(self, frame_image):  # noqa: ANN001 - test ikizi
        return [
            ObjectDetection(
                label="backpack", confidence=0.9, x1=310.0, y1=230.0, x2=330.0, y2=250.0
            )
        ]


def test_pipeline_detects_unattended_bag_after_school_hours(tmp_path: Path) -> None:
    after_school = datetime(2026, 1, 1, 20, 0).timestamp()
    frames = [
        Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=after_school + t,
            index=t,
        )
        for t in range(10)
    ]
    by_frame_index: dict[int, list] = {t: [] for t in range(10)}  # kimse yok

    zone = ZoneConfig(
        name="bahce",
        camera_id="bahce_1",
        polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        active_hours="always",
    )
    unattended_detector = UnattendedDetector(
        detector=_FakeStationaryObjectDetector(),
        zones=[zone],
        school_hours="08:00-17:00",
        stationary_minutes=0.05,  # 3s, testi hizli tutmak icin
        match_distance_ratio=0.05,
        no_person_radius=0.15,
        max_missed_s=2.0,
        labels=["backpack", "handbag", "suitcase"],
        keypoint_conf_threshold=0.3,
    )

    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
        unattended_detector=unattended_detector,
    )

    new_events = pipeline.run()

    assert len(new_events) == 1
    event = new_events[0]
    assert event.event_type == EventType.UNATTENDED
    assert event.severity == Severity.INFO
    assert event.zone_name == "bahce"


class _FakeSmokeFireDetector:
    """Her karede 'yangin var' donen sahte dedektor (model agirligi gerekmez)."""

    def detect(self, frame_image):  # noqa: ANN001 - test ikizi
        return [SmokeFireDetection(label="fire", confidence=0.9, x1=1.0, y1=1.0, x2=2.0, y2=2.0)]


def test_pipeline_detects_smoke_fire_and_writes_critical_event(tmp_path: Path) -> None:
    observations = standing_sequence(duration_s=1.0)
    frames = [
        Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=obs.timestamp,
            index=obs.frame_index,
        )
        for obs in observations
    ]
    by_frame_index = {obs.frame_index: [] for obs in observations}

    smoke_fire_detector = SmokeFireDetector(detector=_FakeSmokeFireDetector())

    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "test.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snapshots",
        smoke_fire_detector=smoke_fire_detector,
    )

    new_events = pipeline.run()

    assert len(new_events) == 1
    event = new_events[0]
    assert event.event_type == EventType.SMOKE_FIRE
    assert event.severity == Severity.CRITICAL


def test_pipeline_smoke_fire_detector_disabled_by_default(tmp_path: Path) -> None:
    observations = standing_sequence(duration_s=1.0)
    pipeline = _build_pipeline(tmp_path, observations)  # smoke_fire_detector=None (varsayilan)

    new_events = pipeline.run()
    assert new_events == []


def test_build_detectors_merges_break_times_into_crowd_and_panic(tmp_path: Path) -> None:
    """schedule.break_times (overrides'tan) CROWD/PANIC bell_times'ina eklenir,
    boylece teneffuste esik yukselir (CLAUDE.md: kalabalik/kosusma normaldir)."""
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text(
        "schedule:\n  break_times: ['10:00-10:15']\n", encoding="utf-8"
    )
    config = load_config("configs/default.yaml", overrides_path=overrides)
    detectors = build_detectors(config, camera_id="bahce_1")

    crowd = next(d for d in detectors if isinstance(d, CrowdDetector))
    panic = next(d for d in detectors if isinstance(d, PanicDetector))
    assert "10:00-10:15" in crowd._bell_times
    assert "10:00-10:15" in panic._bell_times


def test_missing_fight_verifier_falls_back_to_rule_only(tmp_path: Path) -> None:
    """Dogrulayici agirligi git'e girmez; dosya yoksa sistem baslamali ve
    kavga yalnizca kuralla aranmali."""
    from safeschool.analysis.detectors.fight import FightDetector

    overrides = tmp_path / "overrides.yaml"
    overrides.write_text(
        "detectors:\n  fight:\n    verifier_weights: yok/boyle_bir_dosya.pt\n", encoding="utf-8"
    )
    config = load_config("configs/default.yaml", overrides_path=overrides)
    fight = next(d for d in build_detectors(config, "bahce_1") if isinstance(d, FightDetector))
    assert fight._verifier is None


def test_pipeline_persists_event_lifecycle_and_runtime_status(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path, _fall_observations())

    pipeline.run()

    records = pipeline.repository.list_events(camera_id="bahce_1")
    assert records
    # Olay ilk yazildiktan sonra son gorulme ani DB'de checkpoint'lenir.
    assert any(record.last_seen_at > record.started_at for record in records)
    statuses = pipeline.repository.list_runtime_statuses()
    assert len(statuses) == 1
    assert statuses[0].camera_id == "bahce_1"
    assert statuses[0].frames_processed == len(_fall_observations())
    assert statuses[0].event_write_failures == 0


def test_pipeline_reports_capture_to_processed_latency(tmp_path: Path) -> None:
    import time as time_module

    pipeline = _build_pipeline(tmp_path, [])
    frame = Frame(
        image=np.zeros((4, 4, 3), dtype=np.uint8),
        timestamp=100.0,
        index=0,
        captured_monotonic=time_module.monotonic() - 0.25,
    )

    pipeline.process_frame(frame)
    pipeline.close()

    status = pipeline.repository.list_runtime_statuses()[0]
    assert status.last_frame_latency_ms is not None
    assert status.last_frame_latency_ms >= 250.0
