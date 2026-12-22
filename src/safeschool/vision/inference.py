"""Ortak cikarim katmani: model bir kez yuklenir, kameralar arasinda paylasilir.

- `YoloPredictor`: tek bir Ultralytics modeli; `predict(images)` bir listeyi
  tek ileri geciste (batch) isler. Kilitle korunur, birden fazla thread
  guvenle cagirabilir.
- `BatchingPredictor`: kameralarin tek tek gonderdigi kareleri bir worker
  thread'de toplar (`max_batch`, `max_wait_ms`) ve tek ileri geciste isler.
  Her kamera thread'i ayni anda en fazla bir istek bekletir (cagri bloklar),
  bu yuzden kuyruk sirasi kameralar arasinda dogal olarak adildir.
- `ModelRegistry`: ayni (agirlik, guven, cihaz, hassasiyet) icin tek ornek
  dondurur; coklu kamera denetleyicisi tum pipeline'lara ayni registry'yi verir.

Takip (ByteTrack) durumu model nesnesinde DEGIL, kamera basina
`vision.tracker.PoseTracker` icindedir; boylece tek poz modeli birden fazla
kameraya hizmet ederken track ID'ler kameralar arasinda karismaz.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

Device = Literal["auto", "cpu", "cuda"]


def _supports_quantize() -> bool:
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:  # pragma: no cover - cok eski surum
        return False
    return "quantize" in DEFAULT_CFG_DICT


_QUANTIZE_SUPPORTED = _supports_quantize()


def precision_kwargs(half: bool) -> dict[str, Any]:
    """FP16 istegini kurulu Ultralytics surumunun bekledigi argumana cevirir.

    Yeni surumler `half`'i kullanimdan kaldirip `quantize`'a (16 = FP16,
    None = FP32) tasidi; eski surumler yalnizca `half` bilir. FP16 yalnizca
    CUDA'da etkilidir."""
    if _QUANTIZE_SUPPORTED:
        return {"quantize": 16 if half else None}
    return {"half": half}


class Predictor(Protocol):
    """Tek karelik cikarim arayuzu (dogrudan veya toplu)."""

    def predict_one(self, image: np.ndarray) -> Any: ...


class YoloPredictor:
    """Thread-guvenli tek Ultralytics modeli."""

    def __init__(self, weights: str, conf: float, device: Device = "auto", half: bool = False):
        self.weights = weights
        self.conf = conf
        self._model = YOLO(weights)
        self._device = None if device == "auto" else device
        self._precision = precision_kwargs(half)
        self._lock = threading.Lock()

    def predict(self, images: Sequence[np.ndarray]) -> list[Any]:
        if not images:
            return []
        with self._lock:
            return list(
                self._model.predict(
                    list(images),
                    conf=self.conf,
                    device=self._device,
                    verbose=False,
                    **self._precision,
                )
            )

    def predict_one(self, image: np.ndarray) -> Any:
        return self.predict([image])[0]

    def close(self) -> None:
        """Arayuz uyumu (dogrudan modelde kapatilacak kaynak yok)."""


@dataclass
class BatchStats:
    batches: int = 0
    frames: int = 0
    last_batch_ms: float | None = None

    @property
    def mean_batch_size(self) -> float:
        return self.frames / self.batches if self.batches else 0.0


class BatchingPredictor:
    """Kameralar arasi toplu cikarim: tek model, tek worker thread."""

    def __init__(self, inner: YoloPredictor, max_batch: int, max_wait_ms: float) -> None:
        if max_batch < 1:
            raise ValueError("max_batch en az 1 olmali")
        self.weights = inner.weights
        self.conf = inner.conf
        self._inner = inner
        self._max_batch = max_batch
        self._max_wait_s = max(0.0, max_wait_ms) / 1000.0
        self._queue: queue.Queue[tuple[np.ndarray, Future[Any]] | None] = queue.Queue()
        self._stats = BatchStats()
        self._stats_lock = threading.Lock()
        self._closed = threading.Event()
        self._thread = threading.Thread(
            target=self._worker, name=f"batch-{inner.weights}", daemon=True
        )
        self._thread.start()

    @property
    def stats(self) -> BatchStats:
        with self._stats_lock:
            return BatchStats(self._stats.batches, self._stats.frames, self._stats.last_batch_ms)

    def predict_one(self, image: np.ndarray) -> Any:
        if self._closed.is_set():
            raise RuntimeError("BatchingPredictor kapatildi")
        future: Future[Any] = Future()
        self._queue.put((image, future))
        return future.result()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._queue.put(None)
        self._thread.join(timeout=5.0)

    def _collect(self) -> list[tuple[np.ndarray, Future[Any]]] | None:
        first = self._queue.get()
        if first is None:
            return None
        batch = [first]
        deadline = time.monotonic() + self._max_wait_s
        while len(batch) < self._max_batch:
            remaining = deadline - time.monotonic()
            try:
                item = self._queue.get(timeout=max(0.0, remaining)) if remaining > 0 else (
                    self._queue.get_nowait()
                )
            except queue.Empty:
                break
            if item is None:
                self._queue.put(None)  # kapanis isaretini dongu sonuna birak
                break
            batch.append(item)
        return batch

    def _worker(self) -> None:
        while True:
            batch = self._collect()
            if batch is None:
                break
            started = time.monotonic()
            try:
                results = self._inner.predict([image for image, _ in batch])
            except Exception as error:  # her bekleyen kameraya ayni hata iletilir
                for _, future in batch:
                    future.set_exception(error)
                continue
            for (_, future), result in zip(batch, results, strict=True):
                future.set_result(result)
            with self._stats_lock:
                self._stats.batches += 1
                self._stats.frames += len(batch)
                self._stats.last_batch_ms = (time.monotonic() - started) * 1000.0
        # Kapanista kuyrukta kalan istekler beklemede kalmasin.
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[1].set_exception(RuntimeError("BatchingPredictor kapatildi"))


class ModelRegistry:
    """Ayni model ayarlari icin tek ornek; istege bagli kameralar arasi toplu cikarim.

    `max_batch == 1` iken toplama thread'i kurulmaz (tek kamera: ek gecikme yok)."""

    def __init__(self, max_batch: int = 1, max_wait_ms: float = 5.0) -> None:
        if max_batch < 1:
            raise ValueError("max_batch en az 1 olmali")
        self._max_batch = max_batch
        self._max_wait_ms = max_wait_ms
        self._lock = threading.Lock()
        self._models: dict[tuple[str, float, str, bool, bool], Any] = {}

    def get(
        self,
        weights: str,
        conf: float,
        device: Device = "auto",
        half: bool = False,
        *,
        batched: bool = True,
    ) -> Any:
        """Paylasilan tahminciyi dondurur. `batched=False` kirpinti listesi gibi
        kendi icinde toplu calisan kullanicilar icindir (`predict(list)`)."""
        use_batch = batched and self._max_batch > 1
        key = (weights, float(conf), device, bool(half), use_batch)
        with self._lock:
            model = self._models.get(key)
            if model is None:
                direct = YoloPredictor(weights, conf=conf, device=device, half=half)
                model = (
                    BatchingPredictor(direct, self._max_batch, self._max_wait_ms)
                    if use_batch
                    else direct
                )
                self._models[key] = model
                logger.info(
                    "Model yuklendi: %s (conf=%.2f, toplu=%s)", weights, conf, use_batch
                )
            return model

    def batch_stats(self) -> dict[str, BatchStats]:
        with self._lock:
            return {
                model.weights: model.stats
                for model in self._models.values()
                if isinstance(model, BatchingPredictor)
            }

    def close(self) -> None:
        with self._lock:
            models = list(self._models.values())
            self._models.clear()
        for model in models:
            model.close()
