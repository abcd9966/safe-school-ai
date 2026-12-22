"""Coklu kamera denetleyicisi: kamera basina bir pipeline, tek surec.

Her kamera kendi thread'inde kendi `Pipeline`'ini (VideoSource, PoseTracker/
ByteTrack durumu, TrackBuffer, dedektorler, AlertManager) calistirir. Bir
kameranin cokmesi digerlerini etkilemez: denetleyici hatayi kaydeder,
`supervisor.restart_delays_s` araliklariyla o kamerayi yeniden kurar.

- Dosya kaynagi sona erdiginde kamera "finished" olur, yeniden baslatilmaz.
- Canli kaynak (webcam/RTSP) kopmalarini VideoSource kendi icinde yonetir;
  denetleyici yalnizca beklenmedik istisnalarda devreye girer.
- Pipeline kurulumu (model yukleme) kilitle siralanir: ayni anda birden fazla
  thread'in Ultralytics agirligi yuklemesi/indirmesi yarisa yol acabilir.
- Bekci (watchdog): calisan bir kamera `stale_after_s` boyunca hic kare
  islemezse (takilmis RTSP, donmus surucu) pipeline durdurulur ve hata gibi
  ele alinip yeniden kurulur.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from safeschool.alerts.models import Event

logger = logging.getLogger(__name__)

_BUILD_LOCK = threading.Lock()


class PipelineLike(Protocol):
    """`last_progress_monotonic` (istege bagli) varsa bekci onu izler."""

    def run(self, max_frames: int | None = None) -> list[Event]: ...

    def stop(self) -> None: ...


PipelineFactory = Callable[[], PipelineLike]


class WorkerState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    RESTARTING = "restarting"
    FINISHED = "finished"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass(frozen=True)
class WorkerStatus:
    camera_id: str
    state: WorkerState
    restarts: int
    last_error: str | None
    events_created: int
    stale_restarts: int = 0


class CameraWorker:
    def __init__(
        self,
        camera_id: str,
        factory: PipelineFactory,
        restart_delays_s: Sequence[float],
        max_restarts: int | None,
    ) -> None:
        if not restart_delays_s:
            raise ValueError("restart_delays_s bos olamaz")
        self.camera_id = camera_id
        self._factory = factory
        self._restart_delays_s = tuple(restart_delays_s)
        self._max_restarts = max_restarts
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pipeline: PipelineLike | None = None
        self._state = WorkerState.PENDING
        self._restarts = 0
        self._last_error: str | None = None
        self._stale_restarts = 0
        self._stale_detected = False
        self._events: list[Event] = []
        self._thread = threading.Thread(
            target=self._run, name=f"camera-{camera_id}", daemon=True
        )

    @property
    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def status(self) -> WorkerStatus:
        with self._lock:
            return WorkerStatus(
                camera_id=self.camera_id,
                state=self._state,
                restarts=self._restarts,
                last_error=self._last_error,
                events_created=len(self._events),
                stale_restarts=self._stale_restarts,
            )

    def check_stale(self, now_monotonic: float, stale_after_s: float) -> bool:
        """Calisan pipeline `stale_after_s` boyunca ilerlemediyse durdurur.

        Durdurulan pipeline'in `run()`'i donunce worker bunu hata sayip yeniden
        kurar. Pipeline ilerleme bilgisi vermiyorsa bekci devre disidir."""
        with self._lock:
            pipeline = self._pipeline
            if (
                pipeline is None
                or self._state is not WorkerState.RUNNING
                or self._stale_detected
            ):
                return False
            last = getattr(pipeline, "last_progress_monotonic", None)
            if last is None or now_monotonic - float(last) < stale_after_s:
                return False
            self._stale_detected = True
            idle_s = now_monotonic - float(last)
        logger.warning(
            "Kamera %s %.0f sn'dir kare islemiyor; pipeline yeniden kurulacak",
            self.camera_id, idle_s,
        )
        pipeline.stop()
        return True

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            pipeline = self._pipeline
        if pipeline is not None:
            pipeline.stop()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _set_state(self, state: WorkerState) -> None:
        with self._lock:
            self._state = state

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                with _BUILD_LOCK:
                    if self._stop_event.is_set():
                        break
                    pipeline = self._factory()
                with self._lock:
                    self._pipeline = pipeline
                    self._state = WorkerState.RUNNING
                events = pipeline.run()
                with self._lock:
                    self._events.extend(events)
                    self._pipeline = None
                    stale = self._stale_detected
                    self._stale_detected = False
                if stale and not self._stop_event.is_set():
                    with self._lock:
                        self._stale_restarts += 1
                    raise TimeoutError("kare akisi durdu (bekci)")
                if not self._stop_event.is_set():
                    logger.info("Kamera %s kaynagi sona erdi", self.camera_id)
                    self._set_state(WorkerState.FINISHED)
                    return
            except Exception as error:  # bir kamera digerlerini dusurmemeli
                logger.exception("Kamera %s pipeline hatasi", self.camera_id)
                with self._lock:
                    self._pipeline = None
                    self._last_error = f"{type(error).__name__}: {error}"
                    self._restarts += 1
                    restarts = self._restarts
                if self._max_restarts is not None and restarts > self._max_restarts:
                    logger.error(
                        "Kamera %s %d denemeden sonra durduruldu", self.camera_id, restarts - 1
                    )
                    self._set_state(WorkerState.FAILED)
                    return
                delay = self._restart_delays_s[
                    min(restarts - 1, len(self._restart_delays_s) - 1)
                ]
                self._set_state(WorkerState.RESTARTING)
                logger.warning(
                    "Kamera %s %.1f sn sonra yeniden baslatilacak", self.camera_id, delay
                )
                if self._stop_event.wait(delay):
                    break
        self._set_state(WorkerState.STOPPED)


class MultiCameraSupervisor:
    def __init__(
        self,
        factories: Mapping[str, PipelineFactory],
        restart_delays_s: Sequence[float],
        max_restarts: int | None = None,
        stale_after_s: float | None = None,
        watchdog_interval_s: float = 2.0,
    ) -> None:
        if not factories:
            raise ValueError("En az bir kamera gerekir")
        self._workers = [
            CameraWorker(camera_id, factory, restart_delays_s, max_restarts)
            for camera_id, factory in factories.items()
        ]
        self._stale_after_s = stale_after_s
        self._watchdog_interval_s = watchdog_interval_s
        self._watchdog_stop = threading.Event()
        self._watchdog: threading.Thread | None = None

    @property
    def camera_ids(self) -> tuple[str, ...]:
        return tuple(worker.camera_id for worker in self._workers)

    def start(self) -> None:
        for worker in self._workers:
            worker.start()
        if self._stale_after_s is not None:
            self._watchdog = threading.Thread(
                target=self._watch, name="camera-watchdog", daemon=True
            )
            self._watchdog.start()

    def stop(self) -> None:
        self._watchdog_stop.set()
        for worker in self._workers:
            worker.stop()

    def check_stale(self, now_monotonic: float | None = None) -> list[str]:
        """Bayat kameralari durdurur; yeniden kurulacak kamera kimliklerini dondurur."""
        if self._stale_after_s is None:
            return []
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return [
            worker.camera_id
            for worker in self._workers
            if worker.check_stale(now, self._stale_after_s)
        ]

    def _watch(self) -> None:
        while not self._watchdog_stop.wait(self._watchdog_interval_s):
            if not any(worker.is_alive() for worker in self._workers):
                return
            self.check_stale()

    def join(self, timeout: float | None = None) -> bool:
        """Tum kameralar bitene kadar bekler; `timeout` dolarsa False doner."""
        for worker in self._workers:
            worker.join(timeout)
        return not any(worker.is_alive() for worker in self._workers)

    def statuses(self) -> list[WorkerStatus]:
        return [worker.status() for worker in self._workers]

    def events(self) -> list[Event]:
        collected: list[Event] = []
        for worker in self._workers:
            collected.extend(worker.events)
        return collected

    def run(self, poll_s: float = 0.5) -> list[Event]:
        """Baslatir ve tum kameralar bitene (veya Ctrl+C) kadar bekler."""
        self.start()
        try:
            while not self.join(timeout=poll_s):
                pass
        except KeyboardInterrupt:
            logger.info("Kullanici tarafindan durduruldu; kameralar kapatiliyor")
            self.stop()
            self.join()
        return self.events()
