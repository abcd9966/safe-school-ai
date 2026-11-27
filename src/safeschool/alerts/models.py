"""Olay dedektorlerinin ve alarm yoneticisinin paylastigi veri tipleri.

`Event`/`EventStatus` (durum makinesi, kalici kayit) Faz 4'te eklenir.
Faz 3'te dedektorlerin urettigi tek tip `EventCandidate`'tir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Severity(StrEnum):
    """CLAUDE.md Bolum 2: BILGI < UYARI < KRITIK."""

    INFO = "BILGI"
    WARNING = "UYARI"
    CRITICAL = "KRITIK"


class EventType(StrEnum):
    INTRUSION = "INTRUSION"
    FALL = "FALL"
    IMMOBILE = "IMMOBILE"
    FIGHT = "FIGHT"
    CROWD = "CROWD"


@dataclass(frozen=True)
class EventCandidate:
    """Bir dedektorun tek bir degerlendirmede urettigi aday olay.

    Zamansal dogrulama, cooldown ve kalici `Event`'e donusturme
    alerts/manager.py'nin (Faz 4) sorumlulugundadir.
    """

    event_type: EventType
    severity: Severity
    score: float
    camera_id: str
    track_ids: tuple[int, ...]
    timestamp: float
    zone_name: str | None = None
    details: dict[str, float | int | str | bool] = field(default_factory=dict)
