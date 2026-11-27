from __future__ import annotations

from pathlib import Path

import numpy as np

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import EventType
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import Pipeline
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository
from scripts.make_synthetic import fall_then_immobile_sequence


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
