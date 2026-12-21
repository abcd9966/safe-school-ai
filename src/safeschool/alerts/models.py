"""Olay dedektorlerinin ve alarm yoneticisinin paylastigi veri tipleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from uuid import uuid4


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
    WEAPON = "WEAPON"
    # CLAUDE.md Bolum 2 (oncelik sirasiyla)
    VEHICLE = "VEHICLE"
    CLIMB = "CLIMB"
    PANIC = "PANIC"
    UNATTENDED = "UNATTENDED"
    SMOKE_FIRE = "SMOKE_FIRE"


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


class EventStatus(StrEnum):
    """CLAUDE.md Bolum 4 durum makinesi:

    YENI -> INCELENIYOR -> DOGRULANDI
                         -> YANLIS_ALARM
    YENI -> ZAMAN_ASIMI  (kimse bakmazsa; kayit silinmez)
    """

    NEW = "YENI"
    UNDER_REVIEW = "INCELENIYOR"
    CONFIRMED = "DOGRULANDI"
    FALSE_ALARM = "YANLIS_ALARM"
    TIMED_OUT = "ZAMAN_ASIMI"


@dataclass
class Event:
    """Kalici (bu fazda bellek-ici, Faz 5'te SQLite'a yazilacak) olay kaydi.

    `EventCandidate`'ten farkli olarak mutable'dir: durum, skor ve son
    goruldugu an alerts/manager.py tarafindan guncellenir.
    """

    id: int
    event_type: EventType
    severity: Severity
    status: EventStatus
    score: float
    camera_id: str
    track_ids: tuple[int, ...]
    started_at: float
    last_seen_at: float
    zone_name: str | None = None
    details: dict[str, float | int | str | bool] = field(default_factory=dict)
    # `id` alarm yoneticisinin surec-ici sayacidir. DB kaydi ve outbox'un
    # yeniden baslatmalar arasinda guvenle eslesebilmesi icin kalici anahtar
    # ayri tutulur; SQLite'nin sayisal primary key'ine bagimli degildir.
    event_key: str = field(default_factory=lambda: uuid4().hex)
    ended_at: float | None = None
