"""Video kaynaklarini (webcam, dosya, RTSP) ayri bir thread'de okur.

CLAUDE.md ingest sorumlulugu: FPS sinirlama, zaman damgasi, baglanti
koptugunda yeniden baglanma. Dosya kaynaklarinda video sona erdiginde
yeniden baglanma denenmez; temiz kapanis yapilir.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_RECONNECT_DELAYS_S: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)


@dataclass(frozen=True)
class Frame:
    """Tek bir video karesi ve ona ait zaman damgasi."""

    image: np.ndarray
    timestamp: float
    index: int


_LIVE_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "tcp://")


def _is_file_uri(uri: str | int) -> bool:
    """Webcam index (int) veya ag akisi (rtsp/http MJPEG/rtmp/udp...) canli
    kaynaktir; diger string'ler yerel dosya kabul edilir."""
    return isinstance(uri, str) and not uri.lower().startswith(_LIVE_STREAM_SCHEMES)


def _open_capture(uri: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(uri)
    if not capture.isOpened():
        capture.release()
        raise ConnectionError(f"Video kaynagi acilamadi: {uri}")
    return capture


class VideoSource:
    """Webcam index, video dosyasi yolu veya rtsp:// URI'sinden kare okur."""

    def __init__(self, uri: str | int, max_fps: float) -> None:
        if max_fps <= 0:
            raise ValueError("max_fps sifirdan buyuk olmalidir")

        self._uri = uri
        self._min_frame_interval_s = 1.0 / max_fps
        self._is_file = _is_file_uri(uri)
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ended_event = threading.Event()
        self._latest: queue.Queue[Frame] = queue.Queue(maxsize=1)
        self._frame_index = 0

    @property
    def ended(self) -> bool:
        """Dosya kaynagi sonuna ulasildiginda veya kaynak kalici olarak
        kaybedildiginde True olur."""
        return self._ended_event.is_set()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("VideoSource zaten baslatildi")
        self._capture = _open_capture(self._uri)
        self._thread = threading.Thread(target=self._run, name="video-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def read(self, timeout: float = 1.0) -> Frame | None:
        """En guncel kareyi dondurur; hazir degilse `timeout` saniye bekler."""
        try:
            return self._latest.get(timeout=timeout)
        except queue.Empty:
            return None

    def __enter__(self) -> VideoSource:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def _run(self) -> None:
        next_frame_at = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < next_frame_at:
                time.sleep(min(next_frame_at - now, 0.05))
                continue

            assert self._capture is not None
            ok, image = self._capture.read()
            if not ok:
                if self._is_file:
                    logger.info("Video dosyasi sona erdi: %s", self._uri)
                    self._ended_event.set()
                    return
                if not self._reconnect():
                    return
                next_frame_at = time.monotonic()
                continue

            next_frame_at = now + self._min_frame_interval_s
            frame = Frame(image=image, timestamp=time.time(), index=self._frame_index)
            self._frame_index += 1
            self._publish(frame)

    def _publish(self, frame: Frame) -> None:
        try:
            self._latest.put_nowait(frame)
        except queue.Full:
            try:
                self._latest.get_nowait()
            except queue.Empty:
                pass
            self._latest.put_nowait(frame)

    def _reconnect(self) -> bool:
        """Baglanti koptugunda, durdurulana kadar artan aralikla yeniden dener."""
        assert self._capture is not None
        logger.warning("Video kaynagi baglantisi koptu, yeniden baglaniliyor: %s", self._uri)
        self._capture.release()
        self._capture = None

        for delay in itertools.cycle(_RECONNECT_DELAYS_S):
            if self._stop_event.wait(delay):
                return False
            try:
                self._capture = _open_capture(self._uri)
            except ConnectionError:
                logger.debug("Yeniden baglanma denemesi basarisiz: %s", self._uri)
                continue
            logger.info("Video kaynagina yeniden baglanildi: %s", self._uri)
            return True

        return False  # pragma: no cover - itertools.cycle sonsuzdur
