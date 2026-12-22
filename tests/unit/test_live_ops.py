from __future__ import annotations

import json
import threading
import time
from typing import Any

from dashboard.live_ops import (
    AlertFeed,
    FeedMessage,
    camera_state,
    latest_by_event,
    metric,
    parse_prometheus,
    ws_url,
)


def test_ws_url_maps_scheme_and_resume_cursor() -> None:
    assert ws_url("http://localhost:8000") == "ws://localhost:8000/ws/alerts"
    assert ws_url("https://okul.local/api/", after=42) == "wss://okul.local/api/ws/alerts?after=42"
    assert ws_url("localhost:8000") == "ws://localhost:8000/ws/alerts"


class _FakeConnection:
    def __init__(self, messages: list[str], fail_after: bool) -> None:
        self._messages = list(messages)
        self._fail_after = fail_after

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def recv(self, timeout: float) -> str:
        if self._messages:
            return self._messages.pop(0)
        if self._fail_after:
            raise ConnectionError("koptu")
        time.sleep(timeout)
        raise TimeoutError


def test_alert_feed_reconnects_from_last_outbox_id() -> None:
    urls: list[str] = []
    done = threading.Event()

    def connector(url: str, headers: dict[str, str]) -> Any:
        urls.append(url)
        assert headers == {"X-API-Key": "anahtar"}
        if len(urls) == 1:
            first = [
                json.dumps({"id": 1, "outbox_id": 5, "message_type": "event.created"}),
                "bozuk json",
                json.dumps({"id": 1, "outbox_id": 6, "message_type": "event.updated"}),
            ]
            return _FakeConnection(first, fail_after=True)
        done.set()
        return _FakeConnection(
            [json.dumps({"id": 2, "outbox_id": 7, "message_type": "event.created"})],
            fail_after=False,
        )

    feed = AlertFeed("http://api:8000", "anahtar", reconnect_s=0.01, connector=connector).start()
    try:
        assert done.wait(3.0)
        deadline = time.time() + 3.0
        while feed.snapshot().last_seq < 3 and time.time() < deadline:
            time.sleep(0.01)
        snap = feed.snapshot()
    finally:
        feed.stop()
    assert urls[0] == "ws://api:8000/ws/alerts"
    assert urls[1] == "ws://api:8000/ws/alerts?after=6"  # kayip yok, tekrar yok
    assert [m.payload["outbox_id"] for m in snap.messages] == [5, 6, 7]
    assert feed.snapshot(after_seq=2).messages[0].payload["id"] == 2


def test_latest_by_event_keeps_newest_message_per_event() -> None:
    messages = [
        FeedMessage(1, 0.0, {"id": 1, "outbox_id": 1, "status": "YENI"}),
        FeedMessage(2, 0.0, {"id": 2, "outbox_id": 2, "status": "YENI"}),
        FeedMessage(3, 0.0, {"id": 1, "outbox_id": 3, "status": "INCELENIYOR"}),
    ]
    latest = latest_by_event(messages)
    assert [(e["id"], e["status"]) for e in latest] == [(1, "INCELENIYOR"), (2, "YENI")]


def test_parse_prometheus_reads_labels_and_quantiles() -> None:
    text = (
        "# HELP safeschool_up x\n# TYPE safeschool_up gauge\nsafeschool_up 1\n"
        'safeschool_alert_delivery_seconds{quantile="0.95"} 0.42\n'
        'safeschool_camera_stale{camera="bahce_1"} 0\n'
        "bozuk satir {\n"
    )
    values = parse_prometheus(text)
    assert metric(values, "safeschool_up") == 1.0
    assert metric(values, "safeschool_alert_delivery_seconds", quantile="0.95") == 0.42
    assert metric(values, "safeschool_camera_stale", camera="bahce_1") == 0.0
    assert metric(values, "safeschool_camera_stale", camera="yok") is None


def test_camera_state_priority() -> None:
    assert camera_state({"stale": True, "load_shedding_active": True})[0] == "Güncel değil"
    assert camera_state({"event_write_failures": 2})[0] == "Yazım hatası"
    assert camera_state({"load_shedding_active": True}) == ("Yük altında", "part")
    assert camera_state({}) == ("Çalışıyor", "on")
