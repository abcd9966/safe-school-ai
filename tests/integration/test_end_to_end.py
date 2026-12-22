"""Uctan uca: gercek uvicorn API sureci + ayri yazici (pipeline yerine) + WebSocket.

Docker olmadan calisir; Docker Compose ile ayni senaryo `scripts/e2e_docker.sh`
icindedir. Akis: pipeline'in olay yazma yolu (AsyncEventWriter -> SQLite +
outbox, ayni transaction) -> API sureci outbox'u okur -> WebSocket istemcisi
`event.created` mesajini alir -> operator durumu degistirir -> `status_changed`
gelir -> /metrics iletim gecikmesini gosterir.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import websockets

from safeschool.alerts.models import Event, EventStatus, EventType, Severity
from safeschool.api.auth import hash_api_key
from safeschool.storage.db import create_session_factory
from safeschool.storage.event_writer import AsyncEventWriter
from safeschool.storage.repository import EventProvenance, Repository

API_KEY = "e2e-operator-anahtari"
ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def api_server(tmp_path: Path):  # noqa: ANN201
    db_path = tmp_path / "e2e.db"
    Repository(create_session_factory(str(db_path))).create_user(
        "operator_e2e", role="operator", api_key_hash=hash_api_key(API_KEY)
    )
    port = _free_port()
    env = {
        **os.environ,
        "SAFESCHOOL_DB": str(db_path),
        "SAFESCHOOL_CONFIG": str(ROOT / "configs" / "default.yaml"),
        "SAFESCHOOL_OVERRIDES": str(tmp_path / "yok.yaml"),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "safeschool.api.main:app_factory", "--factory",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read().decode(errors="replace") if process.stdout else ""
            pytest.fail(f"API sureci basladiktan sonra kapandi:\n{output}")
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        process.kill()
        pytest.fail("API 30 sn icinde ayaga kalkmadi")
    try:
        yield base, db_path, tmp_path
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def _write_event_like_pipeline(db_path: Path, snapshot_dir: Path) -> None:
    """Pipeline'in olay yazma yolu: snapshot + olay + outbox, arka plan thread'i."""
    writer = AsyncEventWriter(
        Repository(create_session_factory(str(db_path))),
        snapshot_dir,
        max_queue=4,
        provenance=EventProvenance(model_version="yolo11n-pose.pt", pipeline_run_id="e2e"),
    )
    now = time.time()
    writer.submit(
        np.zeros((48, 64, 3), dtype=np.uint8),
        Event(
            id=1, event_type=EventType.FALL, severity=Severity.WARNING,
            status=EventStatus.NEW, score=0.91, camera_id="bahce_1", track_ids=(4,),
            started_at=now, last_seen_at=now, details={"torso_angle_deg": 78.0},
        ),
        created_at=now,
    )
    writer.close()


def test_event_flows_from_writer_to_websocket_and_metrics(api_server) -> None:  # noqa: ANN001
    base, db_path, tmp_path = api_server
    headers = {"X-API-Key": API_KEY}

    ready = httpx.get(f"{base}/health/ready").json()
    assert ready["database"] is True

    async def scenario() -> tuple[dict, dict]:
        url = base.replace("http", "ws") + "/ws/alerts"
        async with websockets.connect(url, additional_headers=headers) as ws:
            await asyncio.to_thread(_write_event_like_pipeline, db_path, tmp_path / "snap")
            created = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            async with httpx.AsyncClient() as client:
                response = await client.patch(
                    f"{base}/events/{created['id']}/status",
                    json={"status": "INCELENIYOR"}, headers=headers,
                )
                assert response.status_code == 200
            changed = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            return created, changed

    created, changed = asyncio.run(scenario())
    assert created["message_type"] == "event.created"
    assert created["event_type"] == "FALL"
    assert created["model_version"] == "yolo11n-pose.pt"
    assert changed["message_type"] == "event.status_changed"
    assert changed["status"] == "INCELENIYOR"

    metrics = httpx.get(f"{base}/metrics", headers=headers).text
    assert "safeschool_alert_delivery_seconds_count 1" in metrics
    assert "safeschool_outbox_pending 0" in metrics

    snapshot = httpx.get(f"{base}/events/{created['id']}/snapshot", headers=headers)
    assert snapshot.status_code == 200
    assert snapshot.headers["content-type"].startswith("image/")


def test_dashboard_reads_live_api(api_server, monkeypatch) -> None:  # noqa: ANN001
    """Panel: outbox WebSocket dinleyicisi canli olayi alir; Sistem sayfasi
    /health/ready + /runtime + /metrics verisini (yuk altinda kamera) gosterir."""
    from streamlit.testing.v1 import AppTest

    from dashboard.live_ops import AlertFeed, latest_by_event
    from safeschool.storage.repository import RuntimeStatus

    base, db_path, tmp_path = api_server
    now = time.time()
    Repository(create_session_factory(str(db_path))).upsert_runtime_status(
        RuntimeStatus(
            camera_id="bahce_1", pipeline_run_id="e2e", last_frame_at=now,
            frames_processed=1200, dropped_frames=3, last_inference_ms=41.0,
            event_queue_depth=0, updated_at=now, last_frame_latency_ms=55.0,
            load_shedding_active=True, processing_ms=88.0,
        )
    )
    feed = AlertFeed(base, API_KEY, reconnect_s=0.1).start()
    try:
        deadline = time.monotonic() + 10.0
        while not feed.snapshot().connected and time.monotonic() < deadline:
            time.sleep(0.05)
        _write_event_like_pipeline(db_path, tmp_path / "snap")
        while not feed.snapshot().messages and time.monotonic() < deadline:
            time.sleep(0.05)
        events = latest_by_event(feed.snapshot().messages)
    finally:
        feed.stop()
    assert events and events[0]["event_type"] == "FALL"
    assert events[0]["message_type"] == "event.created"

    monkeypatch.setenv("SAFESCHOOL_API_URL", base)
    monkeypatch.setenv("SAFESCHOOL_API_KEY", API_KEY)
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"))
    app.run(timeout=30)
    assert not app.exception
    live = " ".join(m.value for m in app.markdown)
    assert "bahce_1" in live and "Yük altında" in live  # coklu kamera karosu (Canli)
    app.sidebar.radio[0].set_value("Sistem")
    app.run(timeout=30)
    assert not app.exception
    page = " ".join(m.value for m in app.markdown)
    assert "bahce_1" in page
    assert "Yük altında" in page
    assert "Olay → panel" in page
    assert any("seyreklestirilebilir" in w.value for w in app.warning)
