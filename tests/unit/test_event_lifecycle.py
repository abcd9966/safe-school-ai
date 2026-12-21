"""Olay yasam dongusu, outbox, ortak analiz sozlesmesi ve saglik metrikleri."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import Event, EventCandidate, EventStatus, EventType, Severity
from safeschool.analysis.runtime import (
    CallableFrameProducer,
    CandidateOrchestrator,
    FrameContext,
    ScheduledProducer,
)
from safeschool.api.auth import hash_api_key
from safeschool.api.main import create_app
from safeschool.config import load_config
from safeschool.pipeline import build_event_provenance
from safeschool.storage.db import create_session_factory
from safeschool.storage.event_writer import SyncEventWriter
from safeschool.storage.repository import (
    MSG_EVENT_CREATED,
    MSG_EVENT_STATUS_CHANGED,
    MSG_EVENT_UPDATED,
    EventProvenance,
    Repository,
    RuntimeStatus,
)

OPERATOR_KEY = "operator-anahtari"


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    return Repository(create_session_factory(str(tmp_path / "test.db")))


def _event(**overrides) -> Event:
    values = dict(
        id=1,
        event_type=EventType.FALL,
        severity=Severity.WARNING,
        status=EventStatus.NEW,
        score=0.9,
        camera_id="bahce_1",
        track_ids=(3,),
        started_at=10.0,
        last_seen_at=10.0,
    )
    values.update(overrides)
    return Event(**values)


def _candidate(severity: Severity = Severity.WARNING, score: float = 0.8) -> EventCandidate:
    return EventCandidate(
        event_type=EventType.FALL,
        severity=severity,
        score=score,
        camera_id="bahce_1",
        track_ids=(1,),
        timestamp=0.0,
    )


def _context(timestamp: float) -> FrameContext:
    return FrameContext(
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        observations=[],
        tracks={},
        camera_id="bahce_1",
        timestamp=timestamp,
        frame_index=int(timestamp * 10),
    )


# --- Ortak analiz sozlesmesi ------------------------------------------------


def test_scheduled_producer_runs_model_only_when_interval_elapsed() -> None:
    calls: list[float] = []

    def analyze(context: FrameContext) -> list[EventCandidate]:
        calls.append(context.timestamp)
        return [_candidate()]

    producer = ScheduledProducer(CallableFrameProducer("model", analyze), interval_s=0.2)
    results = [producer.analyze(_context(t)) for t in (0.0, 0.1, 0.2, 0.3, 0.45)]

    assert calls == [0.0, 0.2, 0.45]
    # Atlanan karelerde son sonuc tekrar kullanilir (k-of-n dogrulamasi bozulmaz).
    assert all(len(result) == 1 for result in results)


def test_scheduled_producer_clears_cache_on_negative_result() -> None:
    answers = iter([[_candidate()], []])
    producer = ScheduledProducer(
        CallableFrameProducer("model", lambda _ctx: next(answers)), interval_s=0.2
    )
    assert len(producer.analyze(_context(0.0))) == 1
    assert producer.analyze(_context(0.25)) == []
    assert producer.analyze(_context(0.3)) == []


def test_scheduled_producer_rejects_negative_interval() -> None:
    with pytest.raises(ValueError):
        ScheduledProducer(CallableFrameProducer("x", lambda _ctx: []), interval_s=-1.0)


def test_orchestrator_merges_all_producers() -> None:
    orchestrator = CandidateOrchestrator(
        [
            CallableFrameProducer("a", lambda _ctx: [_candidate()]),
            CallableFrameProducer("b", lambda _ctx: [_candidate(), _candidate()]),
        ]
    )
    assert orchestrator.producer_names == ("a", "b")
    assert len(orchestrator.analyze(_context(0.0))) == 3


# --- AlertManager kalicilik akisi -----------------------------------------------


def test_alert_manager_reports_new_and_updated_events_for_persistence() -> None:
    manager = AlertManager(confirm_k=1, confirm_n=1, cooldown_s=5.0, timeout_min=15.0)
    created = manager.process([_candidate()], now=1.0)
    assert len(created) == 1
    assert [e.event_key for e in manager.drain_persistence_updates()] == [created[0].event_key]
    assert manager.drain_persistence_updates() == []

    manager.process([_candidate(severity=Severity.CRITICAL)], now=2.0)
    updated = manager.drain_persistence_updates()
    assert len(updated) == 1
    assert updated[0].severity is Severity.CRITICAL
    assert updated[0].last_seen_at == 2.0


def test_alert_manager_sets_ended_at_to_last_candidate_time() -> None:
    manager = AlertManager(confirm_k=1, confirm_n=1, cooldown_s=5.0, timeout_min=15.0)
    manager.process([_candidate()], now=1.0)
    manager.process([_candidate()], now=3.0)
    manager.drain_persistence_updates()

    manager.process([], now=20.0)

    ended = manager.drain_persistence_updates()
    assert len(ended) == 1
    assert ended[0].ended_at == 3.0


# --- Repository: olay yasam dongusu + outbox --------------------------------------


def test_create_event_writes_provenance_and_outbox_in_one_step(repository: Repository) -> None:
    provenance = EventProvenance(
        model_version="yolo11n-pose.pt",
        config_hash="abc",
        zone_version="def",
        pipeline_run_id="run1",
    )
    event_id = repository.create_event(
        _event(), snapshot_path=None, created_at=100.0, provenance=provenance
    )

    record = repository.get_event(event_id)
    assert record is not None
    assert record.model_version == "yolo11n-pose.pt"
    assert record.config_hash == "abc"
    assert record.pipeline_run_id == "run1"
    assert record.last_seen_at == 10.0
    assert record.updated_at == 100.0

    messages = repository.list_pending_outbox()
    assert [(m.event_id, m.message_type) for m in messages] == [(event_id, MSG_EVENT_CREATED)]


def test_domain_update_checkpoints_without_flooding_outbox(repository: Repository) -> None:
    event = _event()
    event_id = repository.create_event(event, snapshot_path=None, created_at=100.0)

    event.last_seen_at = 12.0
    event.score = 0.95
    assert repository.update_event_from_domain(event, updated_at=101.0)
    record = repository.get_event(event_id)
    assert record is not None and record.last_seen_at == 12.0 and record.score == 0.95
    assert len(repository.list_outbox_after(0)) == 1  # yalnizca event.created

    event.severity = Severity.CRITICAL
    repository.update_event_from_domain(event, updated_at=102.0)
    event.ended_at = 13.0
    repository.update_event_from_domain(event, updated_at=103.0)

    types = [m.message_type for m in repository.list_outbox_after(0)]
    assert types == [MSG_EVENT_CREATED, MSG_EVENT_UPDATED, MSG_EVENT_UPDATED]
    record = repository.get_event(event_id)
    assert record is not None
    assert record.severity == Severity.CRITICAL.value
    assert record.ended_at == 13.0


def test_domain_update_does_not_override_operator_status(repository: Repository) -> None:
    event = _event()
    event_id = repository.create_event(event, snapshot_path=None, created_at=100.0)
    repository.update_event_status(event_id, EventStatus.UNDER_REVIEW.value, updated_at=101.0)

    repository.update_event_from_domain(event, updated_at=102.0)

    record = repository.get_event(event_id)
    assert record is not None and record.status == EventStatus.UNDER_REVIEW.value


def test_domain_update_for_unknown_event_returns_false(repository: Repository) -> None:
    assert repository.update_event_from_domain(_event(), updated_at=1.0) is False


def test_status_change_and_timeout_are_published_to_outbox(repository: Repository) -> None:
    first = repository.create_event(_event(), snapshot_path=None, created_at=100.0)
    second = repository.create_event(_event(id=2), snapshot_path=None, created_at=100.0)

    repository.update_event_status(first, EventStatus.UNDER_REVIEW.value, updated_at=110.0)
    timed_out = repository.timeout_new_events_created_before(200.0, now=300.0)

    assert timed_out == [second]
    changes = [
        m.event_id
        for m in repository.list_outbox_after(0)
        if m.message_type == MSG_EVENT_STATUS_CHANGED
    ]
    assert changes == [first, second]


def test_outbox_cursor_and_publish_tracking(repository: Repository) -> None:
    assert repository.last_outbox_id() == 0
    assert repository.first_unpublished_outbox_id() is None
    repository.create_event(_event(), snapshot_path=None, created_at=1.0)
    repository.create_event(_event(id=2), snapshot_path=None, created_at=2.0)
    first, second = repository.list_outbox_after(0)

    repository.mark_outbox_published(first.id, published_at=5.0)

    assert repository.first_unpublished_outbox_id() == second.id
    assert repository.count_pending_outbox() == 1
    assert repository.last_outbox_id() == second.id
    assert [m.id for m in repository.list_outbox_after(first.id)] == [second.id]


def test_legacy_database_is_migrated_with_stable_event_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    connection.execute(
        "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id VARCHAR NOT NULL,"
        " event_type VARCHAR NOT NULL, severity VARCHAR NOT NULL, status VARCHAR NOT NULL,"
        " score FLOAT NOT NULL, started_at FLOAT NOT NULL, ended_at FLOAT,"
        " created_at FLOAT NOT NULL, zone_name VARCHAR, track_ids JSON NOT NULL,"
        " snapshot_path VARCHAR, details JSON NOT NULL)"
    )
    connection.execute(
        "INSERT INTO events (camera_id, event_type, severity, status, score, started_at,"
        " created_at, track_ids, details) VALUES ('bahce_1', 'FALL', 'UYARI', 'YENI', 0.9,"
        " 10.0, 50.0, '[]', '{}')"
    )
    connection.commit()
    connection.close()

    repository = Repository(create_session_factory(str(db_path)))

    record = repository.get_event(1)
    assert record is not None
    assert record.event_key == "legacy-1"
    assert record.last_seen_at == 50.0
    assert record.updated_at == 50.0
    # Yeni olaylar eski DB'ye sorunsuz yazilir.
    assert repository.create_event(_event(), snapshot_path=None, created_at=60.0) == 2


def test_sync_writer_passes_provenance(tmp_path: Path, repository: Repository) -> None:
    writer = SyncEventWriter(
        repository, tmp_path, provenance=EventProvenance(pipeline_run_id="run-x")
    )
    writer.submit(np.zeros((4, 4, 3), dtype=np.uint8), _event(), created_at=1.0)
    record = repository.list_events()[0]
    assert record.pipeline_run_id == "run-x"


def test_event_provenance_is_deterministic_and_tracks_zones() -> None:
    config = load_config("configs/default.yaml")
    camera_id = config.sources[0].id
    first = build_event_provenance(config, camera_id, "run1")
    second = build_event_provenance(config, camera_id, "run2")

    assert first.config_hash == second.config_hash
    assert first.zone_version == second.zone_version
    assert first.pipeline_run_id == "run1"
    assert first.model_version is not None
    assert first.model_version.startswith("yolo11")

    changed = config.model_copy(update={"zones": []})
    assert build_event_provenance(changed, camera_id, "run1").config_hash != first.config_hash


# --- API: hazirlik, runtime metrikleri, outbox WebSocket --------------------------


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(str(tmp_path / "api.db"))
    app.state.repository.create_user(
        "operator1", role="operator", api_key_hash=hash_api_key(OPERATOR_KEY)
    )
    return TestClient(app)


def _status(camera_id: str, updated_at: float, failures: int = 0) -> RuntimeStatus:
    return RuntimeStatus(
        camera_id=camera_id,
        pipeline_run_id="run1",
        last_frame_at=updated_at,
        frames_processed=10,
        dropped_frames=2,
        last_inference_ms=40.0,
        event_queue_depth=0,
        updated_at=updated_at,
        event_write_failures=failures,
    )


def test_readiness_is_degraded_without_any_camera(client: TestClient) -> None:
    body = client.get("/health/ready").json()
    assert body["status"] == "degraded"
    assert body["database"] is True
    assert body["cameras"] == []


def test_readiness_ok_with_fresh_camera_and_degraded_when_stale(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    repository.upsert_runtime_status(_status("bahce_1", updated_at=time.time()))
    body = client.get("/health/ready").json()
    assert body["status"] == "ok"
    assert body["cameras"][0]["dropped_frames"] == 2
    assert body["cameras"][0]["stale"] is False

    repository.upsert_runtime_status(_status("bahce_1", updated_at=time.time() - 3600))
    body = client.get("/health/ready").json()
    assert body["status"] == "degraded"
    assert body["cameras"][0]["stale"] is True


def test_readiness_reports_write_failures(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    repository.upsert_runtime_status(_status("bahce_1", updated_at=time.time(), failures=3))
    body = client.get("/health/ready").json()
    assert body["status"] == "degraded"
    assert any("yazim hatasi" in reason for reason in body["reasons"])


def test_runtime_endpoint_requires_operator(client: TestClient) -> None:
    client.app.state.repository.upsert_runtime_status(_status("bahce_1", time.time()))
    assert client.get("/runtime").status_code == 401
    response = client.get("/runtime", headers={"X-API-Key": OPERATOR_KEY})
    assert response.status_code == 200
    assert response.json()[0]["camera_id"] == "bahce_1"


def test_ws_delivers_undelivered_events_and_marks_published(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    # Pano kapaliyken olusan olay ilk baglanan operatore iletilmeli.
    event_id = repository.create_event(_event(), snapshot_path=None, created_at=100.0)

    with client.websocket_connect(f"/ws/alerts?api_key={OPERATOR_KEY}") as websocket:
        message = websocket.receive_json()
        assert message["id"] == event_id
        assert message["message_type"] == MSG_EVENT_CREATED

        repository.update_event_status(event_id, EventStatus.UNDER_REVIEW.value)
        status_message = websocket.receive_json()
        assert status_message["message_type"] == MSG_EVENT_STATUS_CHANGED
        assert status_message["status"] == EventStatus.UNDER_REVIEW.value

    assert repository.count_pending_outbox() == 0


def test_ws_resumes_from_after_cursor(client: TestClient) -> None:
    repository: Repository = client.app.state.repository
    repository.create_event(_event(), snapshot_path=None, created_at=100.0)
    second = repository.create_event(_event(id=2), snapshot_path=None, created_at=101.0)
    first_outbox = repository.list_outbox_after(0)[0]

    with client.websocket_connect(
        f"/ws/alerts?api_key={OPERATOR_KEY}&after={first_outbox.id}"
    ) as websocket:
        assert websocket.receive_json()["id"] == second
