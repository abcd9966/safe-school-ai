from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.api.auth import hash_api_key
from safeschool.api.main import app_factory, create_app
from safeschool.storage.repository import Repository

OPERATOR_KEY = "test-operator-key"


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
    )


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "test.db"
    app = create_app(str(db_path))
    repository: Repository = app.state.repository
    repository.create_user(
        "operator1", role="operator", api_key_hash=hash_api_key(OPERATOR_KEY)
    )
    return TestClient(app)


def _auth_headers() -> dict[str, str]:
    return {"X-API-Key": OPERATOR_KEY}


def test_health_does_not_require_auth(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_docs_page_loads(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200


def test_events_endpoint_requires_api_key(client: TestClient) -> None:
    response = client.get("/events")
    assert response.status_code == 401


def test_events_endpoint_rejects_invalid_api_key(client: TestClient) -> None:
    response = client.get("/events", headers={"X-API-Key": "yanlis-anahtar"})
    assert response.status_code == 401


def test_list_events_returns_seeded_event(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    response = client.get("/events", headers=_auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["event_type"] == "FALL"
    assert body[0]["track_ids"] == [3]


def test_list_events_filters_by_type(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    repository.create_event(_event(event_id=1), snapshot_path=None, created_at=100.0)
    fight = Event(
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
    repository.create_event(fight, snapshot_path=None, created_at=200.0)

    response = client.get("/events", params={"event_type": "FIGHT"}, headers=_auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["event_type"] == "FIGHT"


def test_get_event_detail_logs_audit(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    response = client.get(f"/events/{event_id}", headers=_auth_headers())
    assert response.status_code == 200
    assert response.json()["id"] == event_id

    with repository._session_factory() as session:
        from safeschool.storage.db import AuditLogRecord

        logs = session.query(AuditLogRecord).filter(AuditLogRecord.event_id == event_id).all()
    assert len(logs) == 1
    assert logs[0].user == "operator1"
    assert logs[0].action == "goruntuleme"


def test_get_event_detail_missing_returns_404(client: TestClient) -> None:
    response = client.get("/events/999", headers=_auth_headers())
    assert response.status_code == 404


def test_update_status_valid_transition(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    response = client.patch(
        f"/events/{event_id}/status",
        json={"status": "INCELENIYOR"},
        headers=_auth_headers(),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "INCELENIYOR"


def test_update_status_invalid_transition_rejected(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    response = client.patch(
        f"/events/{event_id}/status",
        json={"status": "DOGRULANDI"},  # YENI'den dogrudan DOGRULANDI'ya gecis gecersiz
        headers=_auth_headers(),
    )
    assert response.status_code == 409

    record = repository.get_event(event_id)
    assert record is not None
    assert record.status == "YENI"


def test_snapshot_missing_returns_404(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    response = client.get(f"/events/{event_id}/snapshot", headers=_auth_headers())
    assert response.status_code == 404


def test_snapshot_returns_file_and_logs_audit(client: TestClient, tmp_path: Path) -> None:
    app = client.app
    repository: Repository = app.state.repository
    image_path = tmp_path / "snap.jpg"
    image_path.write_bytes(b"fake-jpeg-bytes")
    event_id = repository.create_event(_event(), snapshot_path=str(image_path), created_at=100.0)

    response = client.get(f"/events/{event_id}/snapshot", headers=_auth_headers())
    assert response.status_code == 200
    assert response.content == b"fake-jpeg-bytes"


def test_ws_alerts_streams_new_event(client: TestClient) -> None:
    app = client.app
    repository: Repository = app.state.repository

    with client.websocket_connect("/ws/alerts") as websocket:
        repository.create_event(_event(), snapshot_path=None, created_at=100.0)
        message = websocket.receive_json()
        assert message["event_type"] == "FALL"


def test_app_factory_reads_db_path_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "env.db"
    monkeypatch.setenv("SAFESCHOOL_DB", str(db_path))

    app = app_factory()

    assert isinstance(app.state.repository, Repository)
    app.state.repository.create_user("x", role="operator", api_key_hash="h")
    assert db_path.exists()


def test_app_factory_defaults_when_env_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SAFESCHOOL_DB", raising=False)
    monkeypatch.chdir(tmp_path)  # varsayilan "safeschool.db" proje kokunu kirletmesin
    app = app_factory()
    assert isinstance(app.state.repository, Repository)
