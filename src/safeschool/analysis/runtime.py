"""Kare bazli ve track bazli analiz modullerini tek sozlesmede birlestirir.

Pipeline'in hangi dedektorun piksele, hangisinin yalnizca TrackBuffer'a
ihtiyac duydugunu bilmesi gerekmez. Yeni bir olay turu `CandidateProducer`
uygulayarak eklenir; zaman dogrulamasi yine AlertManager'da kalir.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from safeschool.alerts.models import EventCandidate
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation


@dataclass(frozen=True)
class FrameContext:
    image: np.ndarray
    observations: Sequence[PersonObservation]
    tracks: Mapping[int, TrackHistory]
    camera_id: str
    timestamp: float
    frame_index: int


class CandidateProducer(Protocol):
    name: str

    def analyze(self, context: FrameContext) -> list[EventCandidate]: ...


class TrackCandidateProducer:
    """Mevcut BaseDetector'leri yeni kare-baglamli arayuze uyarlar."""

    def __init__(self, detector: BaseDetector) -> None:
        self.name = detector.__class__.__name__
        self._detector = detector

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        return self._detector.evaluate(
            context.tracks, camera_id=context.camera_id, now=context.timestamp
        )


class CallableFrameProducer:
    """Goruntu/ROI kullanan dedektorler icin hafif adaptor."""

    def __init__(self, name: str, analyze: Callable[[FrameContext], list[EventCandidate]]) -> None:
        self.name = name
        self._analyze = analyze

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        return self._analyze(context)


class ScheduledProducer:
    """Pahali goruntu modelleri icin zaman bazli calisma plani.

    Atlanan karelerde son sonuc tekrar kullanilir. Boylece 3/5 gibi mevcut
    zamansal dogrulama kurallari, modelin daha dusuk FPS'te calismasiyla
    anlamsizlasmaz. Bir sonraki model cagrisi negatif sonuc verdiginde cache
    hemen temizlenir.
    """

    def __init__(self, producer: CandidateProducer, interval_s: float) -> None:
        if interval_s < 0:
            raise ValueError("interval_s negatif olamaz")
        self.name = producer.name
        self._producer = producer
        self._interval_s = interval_s
        self._last_run_at: float | None = None
        self._cached: list[EventCandidate] = []

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        due = (
            self._last_run_at is None
            or self._interval_s == 0
            or context.timestamp - self._last_run_at >= self._interval_s
        )
        if due:
            self._cached = self._producer.analyze(context)
            self._last_run_at = context.timestamp
        return list(self._cached)


class CandidateOrchestrator:
    """Kayitli analiz modullerinden tek bir aday olay akisi uretir."""

    def __init__(self, producers: Sequence[CandidateProducer]) -> None:
        self._producers = list(producers)

    @property
    def producer_names(self) -> tuple[str, ...]:
        return tuple(producer.name for producer in self._producers)

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        for producer in self._producers:
            candidates.extend(producer.analyze(context))
        return candidates


class LoadGovernor:
    """Kare isleme suresini kaynagin kare butcesiyle karsilastirir.

    Ustel ortalama (EMA) isleme suresi, butcenin `enter_ratio` katini
    `enter_after_s` boyunca asarsa seyreklesme baslar; `exit_ratio` altinda
    `exit_after_s` kalirsa biter. Zaman olarak karenin analiz saati kullanilir
    (canli kaynakta monotonik, dosyada PTS). `frame_budget_ms=None` ise
    yonetici kapalidir (ornegin beklemesiz deterministik tekrar oynatma).
    """

    def __init__(
        self,
        frame_budget_ms: float | None,
        enter_ratio: float = 1.0,
        exit_ratio: float = 0.7,
        enter_after_s: float = 3.0,
        exit_after_s: float = 10.0,
        ema_alpha: float = 0.2,
    ) -> None:
        if exit_ratio >= enter_ratio:
            raise ValueError("exit_ratio, enter_ratio'dan kucuk olmali")
        self._budget_ms = frame_budget_ms
        self._enter_ratio = enter_ratio
        self._exit_ratio = exit_ratio
        self._enter_after_s = enter_after_s
        self._exit_after_s = exit_after_s
        self._alpha = ema_alpha
        self._ema_ms: float | None = None
        self._shedding = False
        self._condition_since: float | None = None

    @property
    def shedding(self) -> bool:
        return self._shedding

    @property
    def processing_ms(self) -> float | None:
        return self._ema_ms

    @property
    def load_ratio(self) -> float | None:
        if self._ema_ms is None or not self._budget_ms:
            return None
        return self._ema_ms / self._budget_ms

    def observe(self, processing_ms: float, now: float) -> bool:
        """Bir karenin isleme suresini kaydeder; durum degistiyse True dondurur."""
        self._ema_ms = (
            processing_ms
            if self._ema_ms is None
            else self._alpha * processing_ms + (1 - self._alpha) * self._ema_ms
        )
        ratio = self.load_ratio
        if ratio is None:
            return False
        if self._shedding:
            crossing, hold_s = ratio < self._exit_ratio, self._exit_after_s
        else:
            crossing, hold_s = ratio > self._enter_ratio, self._enter_after_s
        if not crossing:
            self._condition_since = None
            return False
        if self._condition_since is None:
            self._condition_since = now
        if now - self._condition_since >= hold_s:
            self._shedding = not self._shedding
            self._condition_since = None
            return True
        return False


class SheddableProducer:
    """Asiri yukte yalnizca her `slowdown_factor`. karede calisan uretici.

    Atlanan karelerde son sonuc kullanilir (ScheduledProducer ile ayni ilke:
    k-of-n dogrulama seyrek calismayla anlamsizlasmaz). Yuk normale donunce
    her karede calismaya devam eder."""

    def __init__(
        self, producer: CandidateProducer, governor: LoadGovernor, slowdown_factor: int
    ) -> None:
        if slowdown_factor < 2:
            raise ValueError("slowdown_factor en az 2 olmali")
        self.name = producer.name
        self._producer = producer
        self._governor = governor
        self._factor = slowdown_factor
        self._skipped = 0
        self._cached: list[EventCandidate] = []
        self.skipped_total = 0

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        if self._governor.shedding and self._skipped < self._factor - 1:
            self._skipped += 1
            self.skipped_total += 1
            return list(self._cached)
        self._skipped = 0
        self._cached = self._producer.analyze(context)
        return list(self._cached)
