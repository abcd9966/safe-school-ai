from __future__ import annotations

from pathlib import Path

import pytest

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.privacy.retention import delete_expired_snapshots
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository

_SECONDS_PER_DAY = 86400
NOW = 10 * _SECONDS_PER_DAY  # referans "su an"


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    db_path = tmp_path / "test.db"
    return Repository(create_session_factory(str(db_path)))


def _event(event_id: int) -> Event:
    return Event(
        id=event_id,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=EventStatus.CONFIRMED,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(1,),
        started_at=0.0,
        last_seen_at=0.0,
    )


def test_retention_none_is_noop(repository: Repository, tmp_path: Path) -> None:
    snapshot = tmp_path / "old.jpg"
    snapshot.write_bytes(b"x")
    repository.create_event(_event(1), snapshot_path=str(snapshot), created_at=0.0)

    deleted = delete_expired_snapshots(repository, retention_days=None, now=NOW)

    assert deleted == 0
    assert snapshot.exists()
    record = repository.get_event(1)
    assert record is not None
    assert record.snapshot_path == str(snapshot)


def test_retention_deletes_expired_snapshot_file_and_clears_path(
    repository: Repository, tmp_path: Path
) -> None:
    snapshot = tmp_path / "old.jpg"
    snapshot.write_bytes(b"x")
    old_created_at = NOW - 10 * _SECONDS_PER_DAY
    repository.create_event(_event(1), snapshot_path=str(snapshot), created_at=old_created_at)

    deleted = delete_expired_snapshots(repository, retention_days=7, now=NOW)

    assert deleted == 1
    assert not snapshot.exists()
    record = repository.get_event(1)
    assert record is not None
    assert record.snapshot_path is None


def test_retention_keeps_recent_snapshot(repository: Repository, tmp_path: Path) -> None:
    snapshot = tmp_path / "recent.jpg"
    snapshot.write_bytes(b"x")
    recent_created_at = NOW - 1 * _SECONDS_PER_DAY
    repository.create_event(_event(1), snapshot_path=str(snapshot), created_at=recent_created_at)

    deleted = delete_expired_snapshots(repository, retention_days=7, now=NOW)

    assert deleted == 0
    assert snapshot.exists()
    record = repository.get_event(1)
    assert record is not None
    assert record.snapshot_path == str(snapshot)


def test_retention_skips_events_without_snapshot(repository: Repository) -> None:
    old_created_at = NOW - 10 * _SECONDS_PER_DAY
    repository.create_event(_event(1), snapshot_path=None, created_at=old_created_at)

    deleted = delete_expired_snapshots(repository, retention_days=7, now=NOW)
    assert deleted == 0


def test_retention_clears_path_even_if_file_already_missing(
    repository: Repository, tmp_path: Path
) -> None:
    missing_path = tmp_path / "already_gone.jpg"
    old_created_at = NOW - 10 * _SECONDS_PER_DAY
    repository.create_event(_event(1), snapshot_path=str(missing_path), created_at=old_created_at)

    deleted = delete_expired_snapshots(repository, retention_days=7, now=NOW)

    assert deleted == 1
    record = repository.get_event(1)
    assert record is not None
    assert record.snapshot_path is None
