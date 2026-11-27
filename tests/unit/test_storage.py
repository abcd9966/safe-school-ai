from __future__ import annotations

from pathlib import Path

import pytest

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    db_path = tmp_path / "test.db"
    return Repository(create_session_factory(str(db_path)))


def _event(event_id: int = 1, status: EventStatus = EventStatus.NEW) -> Event:
    return Event(
        id=event_id,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=status,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(3,),
        started_at=10.0,
        last_seen_at=10.0,
        zone_name=None,
        details={"hip_drop_speed": 2.1},
    )


def test_create_and_get_event(repository: Repository) -> None:
    event_id = repository.create_event(
        _event(), snapshot_path="data/events/1.jpg", created_at=100.0
    )

    record = repository.get_event(event_id)
    assert record is not None
    assert record.event_type == "FALL"
    assert record.severity == "UYARI"
    assert record.status == "YENI"
    assert record.track_ids == [3]
    assert record.snapshot_path == "data/events/1.jpg"
    assert record.details == {"hip_drop_speed": 2.1}


def test_update_event_status(repository: Repository) -> None:
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)
    repository.update_event_status(event_id, EventStatus.CONFIRMED.value)

    record = repository.get_event(event_id)
    assert record is not None
    assert record.status == "DOGRULANDI"


def test_update_event_status_missing_event_raises(repository: Repository) -> None:
    with pytest.raises(ValueError):
        repository.update_event_status(999, EventStatus.CONFIRMED.value)


def test_list_events_filters_by_type_and_status(repository: Repository) -> None:
    repository.create_event(_event(event_id=1), snapshot_path=None, created_at=100.0)
    fight_event = Event(
        id=2,
        event_type=EventType.FIGHT,
        severity=Severity.WARNING,
        status=EventStatus.NEW,
        score=0.8,
        camera_id="bahce_1",
        track_ids=(1, 2),
        started_at=20.0,
        last_seen_at=20.0,
    )
    repository.create_event(fight_event, snapshot_path=None, created_at=200.0)

    only_fall = repository.list_events(event_type="FALL")
    assert len(only_fall) == 1
    assert only_fall[0].event_type == "FALL"

    only_new = repository.list_events(status="YENI")
    assert len(only_new) == 2


def test_list_events_older_than_and_clear_snapshot(repository: Repository) -> None:
    event_id = repository.create_event(
        _event(), snapshot_path="data/events/1.jpg", created_at=100.0
    )

    old = repository.list_events_older_than(cutoff_created_at=150.0)
    assert len(old) == 1
    assert old[0].id == event_id

    recent = repository.list_events_older_than(cutoff_created_at=50.0)
    assert recent == []

    repository.clear_snapshot_path(event_id)
    record = repository.get_event(event_id)
    assert record is not None
    assert record.snapshot_path is None


def test_audit_log_and_users(repository: Repository) -> None:
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)
    audit_id = repository.log_audit(
        user="operator1", action="goruntuleme", event_id=event_id, timestamp=101.0
    )
    assert audit_id > 0

    user_id = repository.create_user("operator1", role="operator", api_key_hash="hash123")
    assert user_id > 0

    user = repository.get_user_by_username("operator1")
    assert user is not None
    assert user.role == "operator"

    assert repository.get_user_by_username("yok") is None

    by_key = repository.get_user_by_api_key_hash("hash123")
    assert by_key is not None
    assert by_key.username == "operator1"
    assert repository.get_user_by_api_key_hash("yanlis") is None


def test_list_events_filters_by_created_at_range(repository: Repository) -> None:
    repository.create_event(_event(event_id=1), snapshot_path=None, created_at=100.0)
    repository.create_event(_event(event_id=2), snapshot_path=None, created_at=200.0)
    repository.create_event(_event(event_id=3), snapshot_path=None, created_at=300.0)

    assert len(repository.list_events(created_after=150.0)) == 2
    assert len(repository.list_events(created_before=250.0)) == 2
    assert len(repository.list_events(created_after=150.0, created_before=250.0)) == 1


def test_list_events_with_id_greater_than(repository: Repository) -> None:
    first_id = repository.create_event(_event(event_id=1), snapshot_path=None, created_at=100.0)
    second_id = repository.create_event(_event(event_id=2), snapshot_path=None, created_at=200.0)

    newer = repository.list_events_with_id_greater_than(first_id)
    assert [r.id for r in newer] == [second_id]

    assert repository.list_events_with_id_greater_than(second_id) == []
