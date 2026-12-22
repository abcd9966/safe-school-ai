"""Isaretli canli kareleri tarayiciya MJPEG olarak yayinlayan hafif sunucu.

Dashboard'in "Canli" sayfasi `<img src="http://host:port/stream">` ile bu akisi
dogrudan gosterir. Pipeline tek kare sahibidir: her islenen kareyi anotasyonla
(iskelet, bbox, olay isaretleri) `FrameBroadcaster`'a iter; sunucu ayri bir
thread'de baglanan istemcilere push eder. Boylece surecler arasi kare paylasimi
gerekmez.

Coklu kamera: `BroadcasterHub` kamera basina bir yayinci tutar; adresler
`/stream/<kamera_id>` ve `/snapshot/<kamera_id>`, `/cameras` kamera listesini
JSON dondurur. `/stream` (kimliksiz) ilk kamerayi gosterir.

Not: Bu akis, kaydedilen olay goruntulerinden (snapshot) ayridir. Snapshot ham
kalir (CLAUDE.md Bolum 3); anotasyon yalnizca canli onizleme icin, karenin
kopyasi uzerine yapilir.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger(__name__)

_BOUNDARY = "safeschoolframe"
_INDEX_HTML = (
    b"<!doctype html><title>SAFE SCHOOL AI canli</title>"
    b"<body style='margin:0;background:#0e1620'>"
    b"<img src='/stream' style='width:100%;height:auto'>"
    b"</body>"
)


class FrameBroadcaster:
    """En guncel JPEG karesini thread-guvenli tutar ve bekleyenleri uyarir."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: bytes | None = None
        self._seq = 0

    def update(self, jpeg_bytes: bytes) -> None:
        with self._condition:
            self._latest = jpeg_bytes
            self._seq += 1
            self._condition.notify_all()

    def latest(self) -> bytes | None:
        with self._condition:
            return self._latest

    def wait_for_next(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        """`last_seq`'ten yeni bir kare gelene kadar bekler; (seq, jpeg) doner."""
        with self._condition:
            if self._seq == last_seq:
                self._condition.wait(timeout=timeout)
            return self._seq, self._latest


class BroadcasterHub:
    """Kamera basina bir `FrameBroadcaster` (coklu kamera canli gorunumu)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, FrameBroadcaster] = {}

    def get(self, camera_id: str) -> FrameBroadcaster:
        with self._lock:
            return self._items.setdefault(camera_id, FrameBroadcaster())

    def find(self, camera_id: str | None) -> FrameBroadcaster | None:
        with self._lock:
            if camera_id:
                return self._items.get(camera_id)
            return next(iter(self._items.values()), None)

    def camera_ids(self) -> list[str]:
        with self._lock:
            return list(self._items)


def _split_camera(path: str, prefix: str) -> str | None:
    rest = path[len(prefix):].split("?", 1)[0].strip("/")
    return rest or None


def _make_handler(source: FrameBroadcaster | BroadcasterHub) -> type[BaseHTTPRequestHandler]:
    hub = source if isinstance(source, BroadcasterHub) else None

    def resolve(camera_id: str | None) -> FrameBroadcaster | None:
        if hub is None:
            return source if isinstance(source, FrameBroadcaster) else None
        return hub.find(camera_id)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # http.server gurultusunu bastir
            pass

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler arayuzu
            if self.path.startswith("/cameras"):
                body = json.dumps(hub.camera_ids() if hub else ["default"]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/stream"):
                broadcaster = resolve(_split_camera(self.path, "/stream"))
                if broadcaster is None:
                    self.send_error(404, "Kamera yok")
                    return
                self._serve_stream(broadcaster)
            elif self.path.startswith("/snapshot"):
                broadcaster = resolve(_split_camera(self.path, "/snapshot"))
                if broadcaster is None:
                    self.send_error(404, "Kamera yok")
                    return
                self._serve_snapshot(broadcaster)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(_INDEX_HTML)

        def _serve_snapshot(self, broadcaster: FrameBroadcaster) -> None:
            frame = broadcaster.latest()
            if frame is None:
                self.send_error(503, "Henuz kare yok")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.end_headers()
            self.wfile.write(frame)

        def _serve_stream(self, broadcaster: FrameBroadcaster) -> None:
            self.send_response(200)
            self.send_header(
                "Content-Type", f"multipart/x-mixed-replace; boundary={_BOUNDARY}"
            )
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            seq = 0
            try:
                while True:
                    seq, frame = broadcaster.wait_for_next(seq)
                    if frame is None:
                        continue
                    self.wfile.write(f"--{_BOUNDARY}\r\n".encode())
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # istemci sekmeyi kapatti

    return _Handler


def start_mjpeg_server(
    broadcaster: FrameBroadcaster | BroadcasterHub, host: str = "0.0.0.0", port: int = 8090
) -> ThreadingHTTPServer:
    """Arka plan thread'inde MJPEG sunucusu baslatir ve server nesnesini doner."""
    server = ThreadingHTTPServer((host, port), _make_handler(broadcaster))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Canli MJPEG akisi: http://%s:%d/stream", host, port)
    return server
