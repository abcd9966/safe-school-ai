"""Isaretli canli kareleri tarayiciya MJPEG olarak yayinlayan hafif sunucu.

Dashboard'in "Canli" sayfasi `<img src="http://host:port/stream">` ile bu akisi
dogrudan gosterir. Pipeline tek kare sahibidir: her islenen kareyi anotasyonla
(iskelet, bbox, olay isaretleri) `FrameBroadcaster`'a iter; sunucu ayri bir
thread'de baglanan istemcilere push eder. Boylece surecler arasi kare paylasimi
gerekmez.

Not: Bu akis, kaydedilen olay goruntulerinden (snapshot) ayridir. Snapshot ham
kalir (CLAUDE.md Bolum 3); anotasyon yalnizca canli onizleme icin, karenin
kopyasi uzerine yapilir.
"""

from __future__ import annotations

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


def _make_handler(broadcaster: FrameBroadcaster) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # http.server gurultusunu bastir
            pass

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler arayuzu
            if self.path.startswith("/stream"):
                self._serve_stream()
            elif self.path.startswith("/snapshot"):
                self._serve_snapshot()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(_INDEX_HTML)

        def _serve_snapshot(self) -> None:
            frame = broadcaster.latest()
            if frame is None:
                self.send_error(503, "Henuz kare yok")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.end_headers()
            self.wfile.write(frame)

        def _serve_stream(self) -> None:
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
    broadcaster: FrameBroadcaster, host: str = "0.0.0.0", port: int = 8090
) -> ThreadingHTTPServer:
    """Arka plan thread'inde MJPEG sunucusu baslatir ve server nesnesini doner."""
    server = ThreadingHTTPServer((host, port), _make_handler(broadcaster))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Canli MJPEG akisi: http://%s:%d/stream", host, port)
    return server
