"""/metrics, istek sinirlama, API anahtari dondurme ve surumlu DB gecisleri."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.api.auth import hash_api_key
from safeschool.api.main import create_app
from safeschool.api.rate_limit import TokenBucketLimiter
from safeschool.config import load_config
from safeschool.storage.db import create_session_factory, database_url
from safeschool.storage.repository import Repository, RuntimeStatus

OPERATOR_KEY = "operator-anahtari"
ADMIN_KEY = "admin-anahtari"


def _app(tmp_path: Path, **api_overrides: object):  # noqa: ANN202
    config = load_config("configs/default.yaml")
    config = config.model_copy(
        update={"api": config.api.model_copy(update=api_overrides)}
    )
    app = create_app(str(tmp_path / "api.db"), config=None)
    app.state.api_config = config.api
    return app


@pytest.fixture
def app(tmp_path: Path):  # noqa: ANN201
    app = create_app(str(tmp_path / "api.db"))
    repo: Repository = app.state.repository
    repo.create_user("operator1", role="operator", api_key_hash=hash_api_key(OPERATOR_KEY))
    repo.create_user("admin1", role="admin", api_key_hash=hash_api_key(ADMIN_KEY))
    return app


@pytest.fixture
def client(app) -> TestClient:  # noqa: ANN001
    return TestClient(app)


def _event(key: str, created_at: float) -> Event:
    return Event(
        id=1,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=EventStatus.NEW,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(3,),
        started_at=created_at,
        last_seen_at=created_at,
        zone_name=None,
        details={},
        event_key=key,
    )


# --- /metrics -------------------------------------------------------------------


def test_metrics_requires_api_key_by_default(client: TestClient) -> None:
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "yanlis"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": f"Bearer {OPERATOR_KEY}"})
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("text/plain")


def test_metrics_exposes_camera_event_and_delivery_numbers(app, client: TestClient) -> None:  # noqa: ANN001
    repo: Repository = app.state.repository
    now = time.time()
    repo.upsert_runtime_status(
        RuntimeStatus(
            camera_id="bahce_1", pipeline_run_id="r", last_frame_at=now, frames_processed=120,
            dropped_frames=3, last_inference_ms=42.0, event_queue_depth=1, updated_at=now,
            event_write_failures=0, last_frame_latency_ms=55.0, load_shedding_active=True,
            processing_ms=61.5,
        )
    )
    event_id = repo.create_event(_event("e1", now - 2.0), snapshot_path=None, created_at=now - 2.0)
    outbox = repo.list_pending_outbox()
    repo.mark_outbox_published(outbox[0].id, published_at=now - 1.5)

    body = client.get("/metrics", headers={"X-API-Key": OPERATOR_KEY}).text
    assert 'safeschool_camera_frames_processed_total{camera="bahce_1"} 120' in body
    assert 'safeschool_camera_load_shedding{camera="bahce_1"} 1' in body
    assert 'safeschool_camera_processing_ms{camera="bahce_1"} 61.5' in body
    assert 'safeschool_events{camera="bahce_1",type="FALL",status="YENI"} 1' in body
    assert "safeschool_outbox_pending 0" in body
    assert 'safeschool_alert_delivery_seconds{quantile="0.5"} 0.5' in body
    assert "safeschool_alert_delivery_seconds_count 1" in body
    assert event_id > 0
    # Kisisel veri yok: track ID'ler metriklerde gorunmez.
    assert "track" not in body


def test_metrics_can_be_public_when_configured(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path, metrics_require_auth=False))
    assert client.get("/metrics").status_code == 200


# --- Istek sinirlama --------------------------------------------------------------


def test_token_bucket_allows_burst_then_limits_and_refills() -> None:
    limiter = TokenBucketLimiter(per_minute=60, burst=2)  # 1/sn, kova 3
    results = [limiter.allow("a", now=0.0)[0] for _ in range(4)]
    assert results == [True, True, True, False]
    allowed, retry_after = limiter.allow("a", now=0.0)
    assert not allowed and retry_after == pytest.approx(1.0)
    assert limiter.allow("b", now=0.0)[0]  # baska istemci etkilenmez
    assert limiter.allow("a", now=1.01)[0]  # 1 sn sonra bir hak dolar


def test_api_returns_429_when_rate_limit_exceeded(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    config = config.model_copy(
        update={
            "api": config.api.model_copy(
                update={"rate_limit_per_minute": 60, "rate_limit_burst": 1}
            )
        }
    )
    app = create_app(str(tmp_path / "rl.db"), config=config)
    client = TestClient(app)
    codes = [client.get("/events", headers={"X-API-Key": "x"}).status_code for _ in range(4)]
    assert codes[:2] == [401, 401]  # sinir icinde (anahtar gecersiz)
    assert 429 in codes[2:]
    limited = client.get("/events", headers={"X-API-Key": "x"})
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    # Saglik uclari sinira takilmaz.
    assert all(client.get("/health").status_code == 200 for _ in range(5))


# --- API anahtari dondurme ----------------------------------------------------------


def test_user_rotates_own_key_and_old_key_stops_working(app, client: TestClient) -> None:  # noqa: ANN001
    response = client.post("/users/me/rotate-key", headers={"X-API-Key": OPERATOR_KEY})
    assert response.status_code == 200
    new_key = response.json()["api_key"]
    assert new_key != OPERATOR_KEY
    assert client.get("/events", headers={"X-API-Key": OPERATOR_KEY}).status_code == 401
    assert client.get("/events", headers={"X-API-Key": new_key}).status_code == 200
    repo: Repository = app.state.repository
    user = repo.get_user_by_username("operator1")
    assert user is not None and user.api_key_rotated_at is not None
    # Anahtarin kendisi saklanmaz, yalnizca hash'i.
    assert user.api_key_hash == hash_api_key(new_key)


def test_admin_rotates_other_user_key_with_audit(app, client: TestClient) -> None:  # noqa: ANN001
    denied = client.post("/users/admin1/rotate-key", headers={"X-API-Key": OPERATOR_KEY})
    assert denied.status_code == 403
    missing = client.post("/users/yok/rotate-key", headers={"X-API-Key": ADMIN_KEY})
    assert missing.status_code == 404
    ok = client.post("/users/operator1/rotate-key", headers={"X-API-Key": ADMIN_KEY})
    assert ok.status_code == 200
    assert ok.json()["username"] == "operator1"
    repo: Repository = app.state.repository
    with repo._session_factory() as session:
        from safeschool.storage.db import AuditLogRecord

        actions = [
            (r.user, r.action, r.meta)
            for r in session.query(AuditLogRecord).order_by(AuditLogRecord.id)
        ]
    assert ("admin1", "api_anahtari_donduruldu", {"username": "operator1"}) in actions


def test_readiness_mentions_load_shedding(app, client: TestClient) -> None:  # noqa: ANN001
    now = time.time()
    app.state.repository.upsert_runtime_status(
        RuntimeStatus(
            camera_id="giris", pipeline_run_id="r", last_frame_at=now, frames_processed=1,
            dropped_frames=0, last_inference_ms=10.0, event_queue_depth=0, updated_at=now,
            load_shedding_active=True,
        )
    )
    body = client.get("/health/ready").json()
    assert body["status"] == "degraded"
    assert any("yuk altinda" in reason for reason in body["reasons"])
    assert body["cameras"][0]["load_shedding_active"] is True


# --- Surumlu DB gecisleri -------------------------------------------------------------


def _alembic_version(path: Path) -> str:
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]


def test_fresh_database_is_created_at_latest_revision(tmp_path: Path) -> None:
    path = tmp_path / "yeni.db"
    create_session_factory(str(path))
    assert _alembic_version(path) == "0002_load_shedding_key_rotation"
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runtime_status)")}
    assert {"load_shedding_active", "processing_ms", "last_frame_latency_ms"} <= columns


def test_pre_alembic_database_is_upgraded_without_data_loss(tmp_path: Path) -> None:
    path = tmp_path / "eski.db"
    with sqlite3.connect(path) as conn:
        # 9bd69be oncesi sema: yasam dongusu kolonlari ve outbox yok.
        conn.executescript(
            """
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id VARCHAR NOT NULL,
                event_type VARCHAR NOT NULL, severity VARCHAR NOT NULL,
                status VARCHAR NOT NULL, score FLOAT NOT NULL, started_at FLOAT NOT NULL,
                ended_at FLOAT, created_at FLOAT NOT NULL, zone_name VARCHAR,
                track_ids JSON NOT NULL, snapshot_path VARCHAR, details JSON NOT NULL
            );
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT, username VARCHAR NOT NULL UNIQUE,
                role VARCHAR NOT NULL, api_key_hash VARCHAR NOT NULL
            );
            INSERT INTO events (camera_id, event_type, severity, status, score, started_at,
                ended_at, created_at, zone_name, track_ids, snapshot_path, details)
            VALUES ('bahce_1', 'FALL', 'UYARI', 'DOGRULANDI', 0.9, 10.0, 12.0, 11.0,
                NULL, '[1]', NULL, '{}');
            INSERT INTO users (username, role, api_key_hash) VALUES ('mudur', 'admin', 'h');
            """
        )
    repo = Repository(create_session_factory(str(path)))
    assert _alembic_version(path) == "0002_load_shedding_key_rotation"
    record = repo.get_event(1)
    assert record is not None
    assert record.status == "DOGRULANDI"  # operator karari korunur
    assert record.event_key == "legacy-1"
    assert record.last_seen_at == 12.0
    user = repo.get_user_by_username("mudur")
    assert user is not None and user.api_key_rotated_at is None
    # Ikinci acilis no-op olmali (idempotent).
    Repository(create_session_factory(str(path)))
    assert _alembic_version(path) == "0002_load_shedding_key_rotation"


def test_database_url_accepts_paths_and_urls(tmp_path: Path) -> None:
    assert database_url(str(tmp_path / "a.db")).startswith("sqlite:///")
    url = "postgresql+psycopg://kullanici:parola@db:5432/safeschool"
    assert database_url(url) == url


def test_orm_models_match_migrations(tmp_path: Path) -> None:
    """Yeni kolon ORM'e eklenip gecis yazilmazsa bu test kirilir."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from safeschool.storage.db import Base, create_engine_for

    engine = create_engine_for(str(tmp_path / "drift.db"))
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert diff == []


# --- Operator konsolu destek uclari ------------------------------------------


def test_users_me_returns_role(client: TestClient) -> None:
    assert client.get("/users/me").status_code == 401
    res = client.get("/users/me", headers={"X-API-Key": OPERATOR_KEY})
    assert res.status_code == 200
    assert res.json() == {"username": "operator1", "role": "operator"}


def test_event_audit_lists_actions_in_order(client: TestClient, app) -> None:  # noqa: ANN001
    repo: Repository = app.state.repository
    now = time.time()
    event_id = repo.create_event(_event("k1", now), snapshot_path=None, created_at=now)
    headers = {"X-API-Key": OPERATOR_KEY}
    assert client.get(f"/events/{event_id}", headers=headers).status_code == 200
    client.patch(f"/events/{event_id}/status", json={"status": "INCELENIYOR"}, headers=headers)
    res = client.get(f"/events/{event_id}/audit", headers=headers)
    assert res.status_code == 200
    actions = [a["action"] for a in res.json()]
    assert actions == ["goruntuleme", "durum_degisti:INCELENIYOR"]
    assert all(a["user"] == "operator1" for a in res.json())
    assert client.get("/events/999/audit", headers=headers).status_code == 404
    assert client.get(f"/events/{event_id}/audit").status_code == 401


def test_system_summary_reports_modules_without_personal_data(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    app = create_app(str(tmp_path / "s.db"), config=config)
    app.state.repository.create_user("op", role="operator", api_key_hash=hash_api_key("k"))
    with TestClient(app) as c:
        body = c.get("/system", headers={"X-API-Key": "k"}).json()
    assert body["config_loaded"] is True
    assert [s["id"] for s in body["sources"]] == [s.id for s in config.sources]
    modules = {m["key"]: m for m in body["modules"]}
    # Olay duzeyi hedefleri olculmeden acilmayan moduller kapali gorunur.
    assert modules["weapon"]["state"] == "off"
    assert modules["smoke_fire"]["state"] == "off"
    assert modules["fight"]["state"] == "on"
    assert body["sheddable"] == ["VEHICLE", "UNATTENDED", "CROWD"]


def test_system_summary_speaks_english_on_request(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    app = create_app(str(tmp_path / "s.db"), config=config)
    app.state.repository.create_user("op", role="operator", api_key_hash=hash_api_key("k"))
    with TestClient(app) as c:
        tr = c.get("/system", headers={"X-API-Key": "k"}).json()
        en = c.get("/system?lang=en", headers={"X-API-Key": "k"}).json()
        bad = c.get("/system?lang=de", headers={"X-API-Key": "k"})
    tr_mods = {m["key"]: m for m in tr["modules"]}
    en_mods = {m["key"]: m for m in en["modules"]}
    # Ayni moduller ve durumlar; yalnizca metinler degisir.
    assert tr_mods.keys() == en_mods.keys()
    assert all(tr_mods[k]["state"] == en_mods[k]["state"] for k in tr_mods)
    assert tr_mods["fall"]["name"] == "Düşme ve yerde hareketsizlik"
    assert en_mods["fall"]["name"] == "Fall and lying still"
    assert en_mods["weapon"]["state_label"] == "Off · test pending"
    assert "recall 71.0%" in en_mods["fight"]["measured"]
    turkish = set("çğıöşüÇĞİÖŞÜ")
    for m in en["modules"]:
        text = m["name"] + m["state_label"] + m["how"] + (m["measured"] or "")
        assert not turkish & set(text), text
    assert bad.status_code == 422


def test_console_is_served_and_root_redirects(client: TestClient) -> None:
    res = client.get("/", follow_redirects=False)
    assert res.status_code in (302, 307)
    assert res.headers["location"] == "console/"
    page = client.get("/console/")
    assert page.status_code == 200
    assert "Operatör Konsolu" in page.text
    assert "Content-Security-Policy" in page.text
    for asset in ("console.js", "console.css", "icon.svg"):
        assert client.get(f"/console/{asset}").status_code == 200
