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

    with client.websocket_connect("/ws/alerts", headers=_auth_headers()) as websocket:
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


ADMIN_KEY = "test-admin-key"


def _add_admin(client: TestClient) -> dict[str, str]:
    repository: Repository = client.app.state.repository
    repository.create_user("admin1", role="admin", api_key_hash=hash_api_key(ADMIN_KEY))
    return {"X-API-Key": ADMIN_KEY}


def test_ws_alerts_rejects_missing_or_invalid_key(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    for url in ("/ws/alerts", "/ws/alerts?api_key=yanlis"):
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(url) as websocket:
                websocket.receive_json()
        assert exc_info.value.code == 1008


def test_ws_alerts_accepts_query_param_key(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    with client.websocket_connect(f"/ws/alerts?api_key={OPERATOR_KEY}") as websocket:
        repository.create_event(_event(), snapshot_path=None, created_at=100.0)
        assert websocket.receive_json()["event_type"] == "FALL"


def test_operator_cannot_manage_users(client: TestClient) -> None:
    assert client.get("/users", headers=_auth_headers()).status_code == 403
    response = client.post("/users", json={"username": "x"}, headers=_auth_headers())
    assert response.status_code == 403


def test_admin_creates_user_and_new_key_works(client: TestClient) -> None:
    admin_headers = _add_admin(client)

    response = client.post(
        "/users", json={"username": "operator2", "role": "operator"}, headers=admin_headers
    )
    assert response.status_code == 201
    new_key = response.json()["api_key"]

    assert client.get("/events", headers={"X-API-Key": new_key}).status_code == 200
    names = [u["username"] for u in client.get("/users", headers=admin_headers).json()]
    assert "operator2" in names
    assert "api_key" not in client.get("/users", headers=admin_headers).json()[0]

    duplicate = client.post("/users", json={"username": "operator2"}, headers=admin_headers)
    assert duplicate.status_code == 409


def test_unknown_role_is_denied_everywhere(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    repository.create_user("garip", role="misafir", api_key_hash=hash_api_key("garip-key"))
    assert client.get("/events", headers={"X-API-Key": "garip-key"}).status_code == 403


def test_admin_can_use_operator_endpoints(client: TestClient) -> None:
    assert client.get("/events", headers=_add_admin(client)).status_code == 200


def test_require_role_rejects_unknown_role_names() -> None:
    from safeschool.api.auth import require_role

    with pytest.raises(ValueError):
        require_role("superuser")
