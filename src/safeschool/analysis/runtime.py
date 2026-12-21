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
