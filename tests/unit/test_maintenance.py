from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import yaml

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.config import load_config
from safeschool.config_watcher import OverridesWatcher
from safeschool.maintenance import SYSTEM_USER, run_maintenance
from safeschool.storage.db import AuditLogRecord, create_session_factory
from safeschool.storage.repository import Repository

DEFAULT_CONFIG = "configs/default.yaml"


def _event() -> Event:
    return Event(
        id=1,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=EventStatus.NEW,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(1,),
        started_at=0.0,
        last_seen_at=0.0,
    )


@pytest.fixture
def repo_and_factory(tmp_path: Path):
    factory = create_session_factory(str(tmp_path / "m.db"))
    return Repository(factory), factory


def test_stale_new_event_from_previous_session_times_out(repo_and_factory) -> None:
    repository, factory = repo_and_factory
    config = load_config(DEFAULT_CONFIG)
    now = 10_000.0
    timeout_s = config.alerts.timeout_min * 60
    old_id = repository.create_event(_event(), None, created_at=now - timeout_s - 1)
    fresh_id = repository.create_event(_event(), None, created_at=now - 1)

    result = run_maintenance(repository, config, now=now)

    assert result.timed_out_event_ids == [old_id]
    assert repository.get_event(old_id).status == EventStatus.TIMED_OUT.value
    assert repository.get_event(fresh_id).status == EventStatus.NEW.value
    with factory() as session:
        audit = session.query(AuditLogRecord).filter_by(event_id=old_id).one()
    assert audit.user == SYSTEM_USER


def test_maintenance_never_touches_reviewed_events(repo_and_factory) -> None:
    repository, _ = repo_and_factory
    config = load_config(DEFAULT_CONFIG)
    event_id = repository.create_event(_event(), None, created_at=0.0)
    repository.update_event_status(event_id, EventStatus.UNDER_REVIEW.value)

    run_maintenance(repository, config, now=1e9)

    assert repository.get_event(event_id).status == EventStatus.UNDER_REVIEW.value


def test_maintenance_deletes_expired_snapshots_when_retention_set(
    repo_and_factory, tmp_path: Path
) -> None:
    repository, _ = repo_and_factory
    config = load_config(DEFAULT_CONFIG).model_copy(deep=True)
    config.retention.days = 1
    snapshot = tmp_path / "s.jpg"
    snapshot.write_bytes(b"x")
    repository.create_event(_event(), str(snapshot), created_at=0.0)

    result = run_maintenance(repository, config, now=3 * 86400.0)

    assert result.deleted_snapshots == 1
    assert not snapshot.exists()


def test_sqlite_uses_wal_and_busy_timeout(tmp_path: Path) -> None:
    factory = create_session_factory(str(tmp_path / "w.db"))
    with factory() as session:
        conn = session.connection().connection
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] > 0


def test_api_lifespan_runs_maintenance(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from safeschool.api.main import create_app

    config = load_config(DEFAULT_CONFIG)
    app = create_app(str(tmp_path / "api.db"), config=config)
    repository: Repository = app.state.repository
    event_id = repository.create_event(_event(), None, created_at=time.time() - 1e6)

    with TestClient(app):
        deadline = time.time() + 5
        while repository.get_event(event_id).status != EventStatus.TIMED_OUT.value:
            assert time.time() < deadline, "bakim gorevi calismadi"
            time.sleep(0.05)


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _write_overrides(path: Path, break_times: list[str], mtime: float) -> None:
    path.write_text(yaml.safe_dump({"schedule": {"break_times": break_times}}), encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_overrides_watcher_reloads_only_on_change(tmp_path: Path) -> None:
    overrides = tmp_path / "overrides.yaml"
    _write_overrides(overrides, ["10:00-10:15"], mtime=1000)
    clock = _Clock()
    watcher = OverridesWatcher(DEFAULT_CONFIG, overrides, poll_s=5, clock=clock)

    clock.t = 10
    assert watcher.poll() is None  # degisiklik yok

    _write_overrides(overrides, ["12:00-12:30"], mtime=2000)
    clock.t = 12
    assert watcher.poll() is None  # poll araligi dolmadi
    clock.t = 20
    reloaded = watcher.poll()
    assert reloaded is not None
    assert reloaded.schedule.break_times == ["12:00-12:30"]


def test_overrides_watcher_keeps_old_config_on_invalid_file(tmp_path: Path) -> None:
    overrides = tmp_path / "overrides.yaml"
    clock = _Clock()
    watcher = OverridesWatcher(DEFAULT_CONFIG, overrides, poll_s=1, clock=clock)

    _write_overrides(overrides, ["gecersiz"], mtime=3000)
    clock.t = 5
    assert watcher.poll() is None


def test_pipeline_applies_schedule_update_to_crowd_and_panic() -> None:
    from safeschool.analysis.detectors.crowd import CrowdDetector
    from safeschool.analysis.detectors.panic import PanicDetector
    from safeschool.pipeline import Pipeline, build_detectors

    config = load_config(DEFAULT_CONFIG)
    detectors = build_detectors(config, config.sources[0].id)
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._detectors = detectors

    updated = config.model_copy(deep=True)
    updated.schedule.break_times = ["13:00-13:20"]
    pipeline.apply_schedule_update(updated)

    for detector in detectors:
        if isinstance(detector, CrowdDetector | PanicDetector):
            assert "13:00-13:20" in detector._bell_times
