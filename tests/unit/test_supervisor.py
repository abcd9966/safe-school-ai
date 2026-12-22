"""Coklu kamera denetleyicisi: izolasyon, yeniden baslatma, durdurma."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from safeschool.alerts.manager import AlertManager
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import SupervisorConfig
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import Pipeline
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository
from safeschool.supervisor import MultiCameraSupervisor, WorkerState

FAST_DELAYS = [0.01]


class _FinishingPipeline:
    def __init__(self) -> None:
        self.ran = False

    def run(self, max_frames: int | None = None) -> list:
        self.ran = True
        return []

    def stop(self) -> None:
        pass


class _BlockingPipeline:
    """Canli kamera gibi: stop() cagrilana kadar calisir."""

    def __init__(self) -> None:
        self._stop = threading.Event()

    def run(self, max_frames: int | None = None) -> list:
        self._stop.wait(5.0)
        return []

    def stop(self) -> None:
        self._stop.set()


def test_supervisor_requires_cameras() -> None:
    with pytest.raises(ValueError):
        MultiCameraSupervisor({}, restart_delays_s=FAST_DELAYS)


def test_finished_source_is_not_restarted() -> None:
    builds = []

    def factory() -> _FinishingPipeline:
        pipeline = _FinishingPipeline()
        builds.append(pipeline)
        return pipeline

    supervisor = MultiCameraSupervisor({"bahce_1": factory}, restart_delays_s=FAST_DELAYS)
    supervisor.run(poll_s=0.01)

    assert len(builds) == 1 and builds[0].ran
    assert supervisor.statuses()[0].state is WorkerState.FINISHED


def test_crashing_camera_restarts_without_affecting_others() -> None:
    attempts = {"count": 0}

    def flaky_factory() -> _FinishingPipeline:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError("kamera acilamadi")
        return _FinishingPipeline()

    healthy = _BlockingPipeline()
    supervisor = MultiCameraSupervisor(
        {"giris": flaky_factory, "bahce_1": lambda: healthy}, restart_delays_s=FAST_DELAYS
    )
    supervisor.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        statuses = {s.camera_id: s for s in supervisor.statuses()}
        if statuses["giris"].state is WorkerState.FINISHED:
            break
        time.sleep(0.01)

    statuses = {s.camera_id: s for s in supervisor.statuses()}
    assert statuses["giris"].state is WorkerState.FINISHED
    assert statuses["giris"].restarts == 2
    assert "kamera acilamadi" in (statuses["giris"].last_error or "")
    assert statuses["bahce_1"].state is WorkerState.RUNNING

    supervisor.stop()
    assert supervisor.join(timeout=5.0)
    assert {s.camera_id: s.state for s in supervisor.statuses()}["bahce_1"] is (
        WorkerState.STOPPED
    )


def test_camera_marked_failed_after_max_restarts() -> None:
    def broken() -> _FinishingPipeline:
        raise RuntimeError("model yuklenemedi")

    supervisor = MultiCameraSupervisor(
        {"giris": broken}, restart_delays_s=FAST_DELAYS, max_restarts=2
    )
    supervisor.run(poll_s=0.01)

    status = supervisor.statuses()[0]
    assert status.state is WorkerState.FAILED
    assert status.restarts == 3


def test_supervisor_config_rejects_bad_delays() -> None:
    with pytest.raises(ValueError):
        SupervisorConfig(restart_delays_s=[])
    with pytest.raises(ValueError):
        SupervisorConfig(restart_delays_s=[1.0, 0.0])


class _EndlessVideoSource:
    ended = False

    def __init__(self) -> None:
        self._index = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read(self, timeout: float = 1.0) -> Frame | None:
        time.sleep(0.005)
        self._index += 1
        return Frame(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            timestamp=float(self._index),
            index=self._index,
        )


class _NoPeopleTracker:
    def track(self, image, timestamp, frame_index):
        return []


def _real_pipeline(tmp_path: Path, camera_id: str) -> Pipeline:
    return Pipeline(
        video_source=_EndlessVideoSource(),
        tracker=_NoPeopleTracker(),
        track_buffer=TrackBuffer(window_seconds=5.0),
        detectors=[],
        alert_manager=AlertManager(confirm_k=1, confirm_n=1, cooldown_s=1.0, timeout_min=1.0),
        repository=Repository(create_session_factory(str(tmp_path / "multi.db"))),
        camera_id=camera_id,
        snapshot_dir=tmp_path / "snapshots",
        runtime_status_interval_s=1.0,
    )


def test_real_pipelines_run_in_parallel_and_stop_cleanly(tmp_path: Path) -> None:
    supervisor = MultiCameraSupervisor(
        {
            "bahce_1": lambda: _real_pipeline(tmp_path, "bahce_1"),
            "giris": lambda: _real_pipeline(tmp_path, "giris"),
        },
        restart_delays_s=FAST_DELAYS,
    )
    # Semayi worker'lardan once olustur: ayni dosyada eszamanli create_all yarismasin.
    repository = Repository(create_session_factory(str(tmp_path / "multi.db")))
    supervisor.start()
    # Sabit sure yerine kosul: yuk altinda pipeline kurulumu (migrasyon) uzayabilir.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if len(repository.list_runtime_statuses()) == 2:
            break
        time.sleep(0.02)
    supervisor.stop()
    assert supervisor.join(timeout=5.0)

    statuses = {s.camera_id: s for s in repository.list_runtime_statuses()}
    assert set(statuses) == {"bahce_1", "giris"}
    assert all(s.frames_processed > 0 for s in statuses.values())
    assert all(s.state is WorkerState.STOPPED for s in supervisor.statuses())


class _FrozenPipeline:
    """Kare islemeyi birakan canli kamera: ilerleme zamani hic guncellenmez."""

    instances: list[_FrozenPipeline] = []

    def __init__(self) -> None:
        self._stop = threading.Event()
        self.last_progress_monotonic = time.monotonic() - 1000.0
        _FrozenPipeline.instances.append(self)

    def run(self, max_frames: int | None = None) -> list:
        self._stop.wait(5.0)
        return []

    def stop(self) -> None:
        self._stop.set()


def test_watchdog_restarts_camera_that_stopped_processing_frames() -> None:
    _FrozenPipeline.instances = []
    healthy = _BlockingPipeline()
    supervisor = MultiCameraSupervisor(
        {"donmus": _FrozenPipeline, "saglam": lambda: healthy},
        restart_delays_s=FAST_DELAYS,
        stale_after_s=5.0,
        watchdog_interval_s=0.05,
    )
    supervisor.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        status = {s.camera_id: s for s in supervisor.statuses()}["donmus"]
        if status.stale_restarts >= 1 and len(_FrozenPipeline.instances) >= 2:
            break
        time.sleep(0.02)
    supervisor.stop()
    assert supervisor.join(timeout=5.0)
    statuses = {s.camera_id: s for s in supervisor.statuses()}
    assert statuses["donmus"].stale_restarts >= 1
    assert "bekci" in (statuses["donmus"].last_error or "")
    assert len(_FrozenPipeline.instances) >= 2  # yeniden kuruldu
    assert statuses["saglam"].restarts == 0  # saglam kamera etkilenmedi


def test_watchdog_ignores_pipelines_without_progress_info() -> None:
    supervisor = MultiCameraSupervisor(
        {"kamera": _BlockingPipeline}, restart_delays_s=FAST_DELAYS, stale_after_s=0.01
    )
    supervisor.start()
    time.sleep(0.1)
    assert supervisor.check_stale(time.monotonic() + 1000.0) == []
    supervisor.stop()
    assert supervisor.join(timeout=5.0)
