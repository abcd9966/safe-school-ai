"""Video kaynaklarini (webcam, dosya, RTSP) ayri bir thread'de okur.

CLAUDE.md ingest sorumlulugu: FPS sinirlama, zaman damgasi, baglanti
koptugunda yeniden baglanma. Dosya kaynaklarinda video sona erdiginde
yeniden baglanma denenmez; temiz kapanis yapilir.

Zaman yonetimi (her karede uc ayri saat):
- `timestamp`: analiz saati. Dedektorler hiz/sure/cooldown hesaplarini
  bununla yapar. Canli kaynakta duvar saatine sabitlenmis monotonik saattir
  (NTP duzeltmesi veya saat geri alinmasi sureleri bozmaz). Dosya
  kaynaginda videonun kendi zamanidir (PTS): isleme yavaslasa da hizlar ve
  sureler videodaki gercek degerleriyle olculur.
- `captured_wall`: karenin alindigi duvar saati (rapor/kayit).
- `captured_monotonic`: gecikme olcumu (kare alimi -> isleme bitisi).
- `media_time_s`: dosya kaynaklarinda video icindeki konum (saniye).

Kare politikasi: canli kaynakta tuketici geride kalirsa en yeni kare
tutulur (eski kare atlanir, `dropped_frames` artar). Dosya kaynaginda kare
atlanmaz; okuyucu tuketiciyi bekler. `max_fps`, dosyalarda video zamanina
gore ornekleme yapar (30 FPS dosya, max_fps=15 ise her ikinci kare).
`realtime=False` ile dosya beklemeden, mumkun olan en hizli sekilde
oynatilir (yeniden oynatma/replay testleri icin).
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
    """Tek bir video karesi ve ona ait zaman bilgileri (modul docstring'i)."""

    image: np.ndarray
    timestamp: float
    index: int
    captured_wall: float | None = None
    captured_monotonic: float | None = None
    media_time_s: float | None = None


class AnchoredClock:
    """Duvar saatine bir kez sabitlenen, sonra monotonik ilerleyen saat.

    Uzun calismada duvar saatinden kayma (drift) NTP'nin duzelttigi kadar
    kucuktur; buna karsilik geri sicrama hic olmaz."""

    def __init__(self) -> None:
        self._wall_anchor = time.time()
        self._monotonic_anchor = time.monotonic()

    def at(self, monotonic_time: float) -> float:
        return self._wall_anchor + (monotonic_time - self._monotonic_anchor)

    def from_media(self, media_time_s: float) -> float:
        return self._wall_anchor + media_time_s


_LIVE_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "tcp://")


def _is_file_uri(uri: str | int) -> bool:
    """Webcam index (int) veya ag akisi (rtsp/http MJPEG/rtmp/udp...) canli
    kaynaktir; diger string'ler yerel dosya kabul edilir."""
    return isinstance(uri, str) and not uri.lower().startswith(_LIVE_STREAM_SCHEMES)


def _capture_property(capture: cv2.VideoCapture, prop: int) -> float | None:
    getter = getattr(capture, "get", None)
    if getter is None:
        return None
    try:
        value = float(getter(prop))
    except (TypeError, ValueError, cv2.error):
        return None
    return value if value == value else None  # NaN -> None


def _media_time_s(capture: cv2.VideoCapture, decoded_count: int) -> float | None:
    """Son okunan karenin video icindeki zamani; once PTS, yoksa FPS tahmini."""
    msec = _capture_property(capture, cv2.CAP_PROP_POS_MSEC)
    if msec is not None and msec > 0:
        return msec / 1000.0
    fps = _capture_property(capture, cv2.CAP_PROP_FPS)
    if fps is not None and fps > 0:
        return (decoded_count - 1) / fps
    return None


def _open_capture(uri: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(uri)
    if not capture.isOpened():
        capture.release()
        raise ConnectionError(f"Video kaynagi acilamadi: {uri}")
    return capture


class VideoSource:
    """Webcam index, video dosyasi yolu veya rtsp:// URI'sinden kare okur."""

    def __init__(self, uri: str | int, max_fps: float, realtime: bool = True) -> None:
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
        self._dropped_frames = 0
        self._decoded_count = 0
        self._last_media_time: float | None = None
        # Canli kaynak her zaman gercek zamanlidir; bayrak yalnizca dosyalari etkiler.
        self._realtime = realtime or not self._is_file
        self._clock: AnchoredClock | None = None  # start() icinde sabitlenir

    @property
    def ended(self) -> bool:
        """Dosya kaynagi sonuna ulasildiginda veya kaynak kalici olarak
        kaybedildiginde True olur."""
        return self._ended_event.is_set()

    @property
    def dropped_frames(self) -> int:
        """Tuketici geride kaldiginda "en yeni kare" politikasi ile atlanan sayi."""
        return self._dropped_frames

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("VideoSource zaten baslatildi")
        self._capture = _open_capture(self._uri)
        self._clock = AnchoredClock()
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
            if self._realtime and now < next_frame_at:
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

            self._decoded_count += 1
            media_time = (
                _media_time_s(self._capture, self._decoded_count) if self._is_file else None
            )
            if media_time is not None and self._should_skip_media_frame(media_time):
                continue  # max_fps ornekleme: pacing beklemeden sonraki kareye gec

            assert self._clock is not None
            captured_monotonic = time.monotonic()
            next_frame_at = now + self._min_frame_interval_s
            frame = Frame(
                image=image,
                timestamp=(
                    self._clock.from_media(media_time)
                    if media_time is not None
                    else self._clock.at(captured_monotonic)
                ),
                index=self._frame_index,
                captured_wall=time.time(),
                captured_monotonic=captured_monotonic,
                media_time_s=media_time,
            )
            self._frame_index += 1
            if self._is_file:
                self._publish_blocking(frame)
            else:
                self._publish(frame)

    def _should_skip_media_frame(self, media_time: float) -> bool:
        # Kucuk tolerans: 30 FPS'de 2. kare 0.0667 s'dir, 1/15 ile ayni sayilmali.
        tolerance = self._min_frame_interval_s * 0.05
        if (
            self._last_media_time is not None
            and media_time - self._last_media_time < self._min_frame_interval_s - tolerance
        ):
            return True
        self._last_media_time = media_time
        return False

    def _publish_blocking(self, frame: Frame) -> None:
        """Dosya kaynagi: kare atlanmaz, tuketici yer acana kadar beklenir."""
        while not self._stop_event.is_set():
            try:
                self._latest.put(frame, timeout=0.1)
                return
            except queue.Full:
                continue

    def _publish(self, frame: Frame) -> None:
        try:
            self._latest.put_nowait(frame)
        except queue.Full:
            self._dropped_frames += 1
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
