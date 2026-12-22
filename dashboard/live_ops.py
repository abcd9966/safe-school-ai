"""Panelin canli islem yardimcilari (Streamlit'ten bagimsiz, test edilebilir).

- `AlertFeed`: API'nin outbox WebSocket'ini (`/ws/alerts`) arka plan
  thread'inde dinler, son mesajlari tutar; baglanti koparsa son gorulen
  `outbox_id` ile (`?after=`) kaldigi yerden devam eder, bildirim kaybolmaz.
- `parse_prometheus`: `/metrics` metnini (etiket, deger) sozlugune cevirir.
- `camera_state`: `/runtime` kaydindan kamera durum etiketi uretir.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

Connector = Callable[..., Any]


def ws_url(api_url: str, after: int | None = None) -> str:
    base = api_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    elif "://" not in base:
        base = "ws://" + base
    url = f"{base}/ws/alerts"
    return f"{url}?after={after}" if after is not None else url


@dataclass
class FeedMessage:
    seq: int
    received_at: float
    payload: dict[str, Any]


@dataclass
class FeedSnapshot:
    connected: bool
    last_error: str | None
    messages: list[FeedMessage] = field(default_factory=list)
    last_seq: int = 0


def _default_connector(url: str, headers: dict[str, str]) -> Any:
    from websockets.sync.client import connect

    return connect(url, additional_headers=headers, open_timeout=3.0)


class AlertFeed:
    """Outbox WebSocket dinleyicisi (thread-guvenli)."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        max_items: int = 100,
        reconnect_s: float = 2.0,
        connector: Connector = _default_connector,
    ) -> None:
        self._api_url = api_url
        self._headers = {"X-API-Key": api_key}
        self._reconnect_s = reconnect_s
        self._connector = connector
        self._lock = threading.Lock()
        self._messages: deque[FeedMessage] = deque(maxlen=max_items)
        self._seq = 0
        self._last_outbox_id: int | None = None
        self._connected = False
        self._last_error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="alert-feed", daemon=True)

    def start(self) -> AlertFeed:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def snapshot(self, after_seq: int = 0) -> FeedSnapshot:
        with self._lock:
            return FeedSnapshot(
                connected=self._connected,
                last_error=self._last_error,
                messages=[m for m in self._messages if m.seq > after_seq],
                last_seq=self._seq,
            )

    def _record(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            self._messages.append(FeedMessage(self._seq, time.time(), payload))
            outbox_id = payload.get("outbox_id")
            if isinstance(outbox_id, int):
                self._last_outbox_id = outbox_id

    def _set_state(self, connected: bool, error: str | None) -> None:
        with self._lock:
            self._connected = connected
            self._last_error = error

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                after = self._last_outbox_id
            try:
                connection = self._connector(ws_url(self._api_url, after), self._headers)
                with connection as ws:
                    self._set_state(True, None)
                    while not self._stop.is_set():
                        try:
                            raw = ws.recv(timeout=1.0)
                        except TimeoutError:
                            continue
                        try:
                            payload = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        if isinstance(payload, dict):
                            self._record(payload)
            except Exception as error:  # ag hatasi: bekle ve yeniden baglan
                self._set_state(False, f"{type(error).__name__}: {error}")
            else:
                self._set_state(False, None)
            self._stop.wait(self._reconnect_s)


def latest_by_event(messages: list[FeedMessage]) -> list[dict[str, Any]]:
    """Ayni olayin birden fazla mesajindan (olusturma, guncelleme, durum) en
    yenisini tutar; en yeni olay basta."""
    latest: dict[Any, dict[str, Any]] = {}
    for message in messages:
        event_id = message.payload.get("id")
        if event_id is not None:
            latest[event_id] = message.payload
    return sorted(latest.values(), key=lambda p: p.get("outbox_id", 0), reverse=True)


_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)$")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')

MetricKey = tuple[str, tuple[tuple[str, str], ...]]


def parse_prometheus(text: str) -> dict[MetricKey, float]:
    values: dict[MetricKey, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line.strip())
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        labels = tuple(sorted(_LABEL.findall(raw_labels or "")))
        try:
            values[(name, labels)] = float(raw_value)
        except ValueError:
            continue
    return values


def metric(values: dict[MetricKey, float], name: str, **labels: str) -> float | None:
    return values.get((name, tuple(sorted(labels.items()))))


def camera_state(camera: dict[str, Any]) -> tuple[str, str]:
    """(etiket, css sinifi): bayat > yazim hatasi > yuk altinda > normal."""
    if camera.get("stale"):
        return "Güncel değil", "off"
    if camera.get("event_write_failures"):
        return "Yazım hatası", "off"
    if camera.get("load_shedding_active"):
        return "Yük altında", "part"
    return "Çalışıyor", "on"
