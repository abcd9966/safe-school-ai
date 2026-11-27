"""Tum olay dedektorlerinin uyguladigi ortak arayuz.

Dedektorler yalnizca `TrackHistory` nesneleri (keypoint/bbox dizileri)
uzerinde calisir; kareye (piksellere) erismez (CLAUDE.md Bolum 4). Her
`evaluate` cagrisi, o anki aktif track gecmislerinin tam penceresini alir
ve bagimsiz olarak yeniden degerlendirir; zamansal dogrulama, cooldown ve
tekrar bastirma alerts/manager.py'nin (Faz 4) sorumlulugundadir.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from safeschool.alerts.models import EventCandidate
from safeschool.analysis.track_buffer import TrackHistory


class BaseDetector(ABC):
    @abstractmethod
    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        """Aktif track gecmislerine gore sifir veya daha fazla aday olay dondurur."""
