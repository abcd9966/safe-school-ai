"""Olay kaydini (snapshot JPEG + SQLite satiri) ana donguden ayiran yazici.

`Pipeline.process_frame` icinde `cv2.imwrite` ve SQLite yazimi senkron
calistiginda disk/kilit gecikmesi kare islemeyi durdurur. `AsyncEventWriter`
bu isi tek bir arka plan thread'ine tasir: siralama korunur (FIFO), ana
dongu yalnizca kuyruga ekler. `close()` kuyruktaki her seyi yazip bitirir.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from safeschool.alerts.models import Event
from safeschool.storage.repository import EventProvenance, Repository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _WriteJob:
    image: np.ndarray
    event: Event
    created_at: float


@dataclass(frozen=True)
class _UpdateJob:
    event: Event
    updated_at: float


def snapshot_filename(event: Event) -> str:
    """Oturumlar ve kameralar arasinda benzersiz snapshot dosya adi.

    `Event.id` sureç-ici bir sayactir ve her yeniden baslatmada 1'den baslar;
    tek basina kullanilirsa yeni oturumun dosyasi eski olayin goruntusunun
    uzerine yazar. Kamera + rastgele sonek bunu onler."""
    return f"{event.camera_id}_{event.event_type.value}_{event.id}_{uuid.uuid4().hex[:12]}.jpg"


def save_snapshot(snapshot_dir: Path, image: np.ndarray, event: Event) -> str | None:
    """Snapshot'i kaydeder; yazilamazsa None doner (olay kaydi yine de yazilir:
    olay meta verisi goruntuden onemlidir, eksik goruntu panoda gorunur)."""
    path = snapshot_dir / snapshot_filename(event)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        logger.error("Snapshot yazilamadi: %s (olay #%s)", path, event.id)
        return None
    return str(path)


class SyncEventWriter:
    """Ayni thread'de yazar (testler ve basit kullanim icin varsayilan)."""

    def __init__(
        self,
        repository: Repository,
        snapshot_dir: Path,
        provenance: EventProvenance | None = None,
    ) -> None:
        self._repository = repository
        self._snapshot_dir = snapshot_dir
        self._provenance = provenance

    def submit(self, image: np.ndarray, event: Event, created_at: float) -> None:
        snapshot_path = save_snapshot(self._snapshot_dir, image, event)
        self._repository.create_event(
            event, snapshot_path, created_at=created_at, provenance=self._provenance
        )

    def update(self, event: Event, updated_at: float) -> None:
        self._repository.update_event_from_domain(event, updated_at=updated_at)

    @property
    def pending(self) -> int:
        return 0

    @property
    def failures(self) -> int:
        return 0

    def close(self) -> None:
        return None


class AsyncEventWriter:
    def __init__(
        self,
        repository: Repository,
        snapshot_dir: Path,
        max_queue: int,
        save: Callable[[Path, np.ndarray, Event], str] = save_snapshot,
        provenance: EventProvenance | None = None,
    ) -> None:
        self._repository = repository
        self._snapshot_dir = snapshot_dir
        self._save = save
        self._provenance = provenance
        self._failures = 0
        self._queue: queue.Queue[_WriteJob | _UpdateJob | None] = queue.Queue(
            maxsize=max_queue
        )
        self._thread = threading.Thread(target=self._worker, name="event-writer", daemon=True)
        self._closed = False
        self._thread.start()

    def submit(self, image: np.ndarray, event: Event, created_at: float) -> None:
        if self._closed:
            raise RuntimeError("AsyncEventWriter kapatildi")
        # Kuyruk doluysa beklenir: olay kaybetmek kare gecikmesinden daha kotudur.
        self._queue.put(
            _WriteJob(image=image.copy(), event=deepcopy(event), created_at=created_at)
        )

    def update(self, event: Event, updated_at: float) -> None:
        if self._closed:
            raise RuntimeError("AsyncEventWriter kapatildi")
        self._queue.put(_UpdateJob(event=deepcopy(event), updated_at=updated_at))

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    @property
    def failures(self) -> int:
        """Basarisiz snapshot/DB yazim sayisi (saglik metriklerine raporlanir)."""
        return self._failures

    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if isinstance(job, _WriteJob):
                    snapshot_path = self._save(self._snapshot_dir, job.image, job.event)
                    self._repository.create_event(
                        job.event,
                        snapshot_path,
                        created_at=job.created_at,
                        provenance=self._provenance,
                    )
                else:
                    self._repository.update_event_from_domain(
                        job.event, updated_at=job.updated_at
                    )
            except Exception:
                self._failures += 1
                logger.exception("Olay yazilamadi (olay #%s)", job.event.id if job else "?")
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        self._queue.join()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join()
