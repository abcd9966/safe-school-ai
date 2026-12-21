"""Aday olaylari (EventCandidate) kalici olaylara (Event) cevirir.

Sorumluluklar (CLAUDE.md Bolum 4):
- Zamansal dogrulama: son `confirm_n` degerlendirmenin en az `confirm_k`
  tanesinde ayni olay (kamera+tur+track'ler) tekrar etmeli.
- Cooldown: ayni olay aktif oldugu surece tek bir `Event` guncellenir;
  yeni bir `Event` ancak `cooldown_s`den uzun bir sessizlik sonrasi
  olusturulur.
- Durum makinesi ve zaman asimi.
- Olay turune ozel onay kurali (`ConfirmRule`): hizli olaylar (FALL, WEAPON)
  kisa pencereyle, birkac saniyelik sureklilik isteyen olaylar (SMOKE_FIRE,
  CLIMB) `min_duration_s` ile onaylanabilir. Tanimsiz turler global k-of-n
  kuralini kullanir.

Dedektorler (Faz 3) sureklilik suresince HER degerlendirmede aday uretir;
"tek bir karelik gurultu" (bir kerelik aday) boylece k-of-n esigini
gecemez ve alarm uretmez.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from safeschool.alerts.models import Event, EventCandidate, EventStatus, EventType, Severity

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.WARNING: 1,
    Severity.CRITICAL: 2,
}

_VALID_TRANSITIONS: dict[EventStatus, frozenset[EventStatus]] = {
    EventStatus.NEW: frozenset({EventStatus.UNDER_REVIEW, EventStatus.TIMED_OUT}),
    EventStatus.UNDER_REVIEW: frozenset({EventStatus.CONFIRMED, EventStatus.FALSE_ALARM}),
    EventStatus.CONFIRMED: frozenset(),
    EventStatus.FALSE_ALARM: frozenset(),
    EventStatus.TIMED_OUT: frozenset(),
}

Key = tuple[str, EventType, str | None, frozenset[int]]


def is_valid_transition(current: EventStatus, new_status: EventStatus) -> bool:
    """Durum makinesinde `current` -> `new_status` gecisi gecerli mi?"""
    return new_status in _VALID_TRANSITIONS[current]


def apply_transition(event: Event, new_status: EventStatus) -> None:
    """Durum makinesindeki gecerli bir gecisi uygular; gecersizse ValueError."""
    if not is_valid_transition(event.status, new_status):
        raise ValueError(
            f"Gecersiz durum gecisi: {event.status.value} -> {new_status.value}"
        )
    event.status = new_status


def _candidate_key(candidate: EventCandidate) -> Key:
    """Olaylari gruplar: ayni kamera+tur+bolge+track kumesi ayni olaydir.

    `zone_name` dahil edilir cunku track_ids'i olmayan (ornek: VEHICLE)
    veya ayni track_ids'e sahip adaylar farkli bolgelerde ayri olaylar
    olarak ele alinmalidir.
    """
    return (
        candidate.camera_id,
        candidate.event_type,
        candidate.zone_name,
        frozenset(candidate.track_ids),
    )


@dataclass(frozen=True)
class ConfirmRule:
    """Bir olay turu icin zamansal dogrulama kurali.

    Son `confirm_n` degerlendirmenin en az `confirm_k` tanesinde aday olmali
    VE ilk adaydan bu yana en az `min_duration_s` gecmis olmalidir.
    """

    confirm_k: int
    confirm_n: int
    min_duration_s: float = 0.0

    def __post_init__(self) -> None:
        if self.confirm_k <= 0 or self.confirm_n <= 0:
            raise ValueError("confirm_k ve confirm_n sifirdan buyuk olmalidir")
        if self.confirm_k > self.confirm_n:
            raise ValueError("confirm_k, confirm_n'den buyuk olamaz")
        if self.min_duration_s < 0:
            raise ValueError("min_duration_s negatif olamaz")


@dataclass
class _TrackingState:
    window: deque[bool] = field(default_factory=deque)
    event: Event | None = None
    last_candidate_at: float | None = None
    first_candidate_at: float | None = None


class AlertManager:
    def __init__(
        self,
        confirm_k: int,
        confirm_n: int,
        cooldown_s: float,
        timeout_min: float,
        per_type: Mapping[EventType, ConfirmRule] | None = None,
    ) -> None:
        self._default_rule = ConfirmRule(confirm_k=confirm_k, confirm_n=confirm_n)
        if cooldown_s < 0:
            raise ValueError("cooldown_s negatif olamaz")
        if timeout_min <= 0:
            raise ValueError("timeout_min sifirdan buyuk olmalidir")

        self._per_type: dict[EventType, ConfirmRule] = dict(per_type or {})
        self._cooldown_s = cooldown_s
        self._timeout_s = timeout_min * 60.0
        self._states: dict[Key, _TrackingState] = {}
        self._all_events: dict[int, Event] = {}
        # Pipeline bu listeyi bosaltarak kalici olay kaydini asenkron yazar.
        # Event nesnesi ayni surec icinde mutable oldugu icin anahtar bazli
        # sozluk, ayni olay icin kuyruga gereksiz kopya eklenmesini onler.
        self._dirty_events: dict[str, Event] = {}
        self._next_id = 1

    def process(self, candidates: Sequence[EventCandidate], now: float) -> list[Event]:
        """Bu tick'teki adaylari isler; yeni olusturulan `Event`leri dondurur."""
        by_key: dict[Key, EventCandidate] = {}
        for candidate in candidates:
            key = _candidate_key(candidate)
            if key not in by_key or candidate.score > by_key[key].score:
                by_key[key] = candidate

        # 1) Bilinen her key'in penceresini guncelle (bu tick'te gorulmeyenler False alir).
        for key, state in self._states.items():
            present = key in by_key
            state.window.append(present)
            while len(state.window) > self._rule_for(key[1]).confirm_n:
                state.window.popleft()
            if present:
                state.last_candidate_at = now

        # 2) Ilk kez gorulen key'ler icin yeni takip durumu olustur.
        for key in by_key:
            if key not in self._states:
                state = _TrackingState(last_candidate_at=now, first_candidate_at=now)
                state.window.append(True)
                self._states[key] = state

        # 3) Aktif Event'i guncelle veya k-of-n esigi gecildiyse yenisini olustur.
        new_events: list[Event] = []
        for key, candidate in by_key.items():
            state = self._states[key]
            if state.event is not None:
                state.event.last_seen_at = now
                state.event.score = candidate.score
                state.event.details = candidate.details
                if _SEVERITY_RANK[candidate.severity] > _SEVERITY_RANK[state.event.severity]:
                    state.event.severity = candidate.severity
                self._mark_dirty(state.event)
                continue
            if self._is_confirmed(state, candidate.event_type, now):
                event = self._create_event(candidate, now)
                state.event = event
                new_events.append(event)
                self._mark_dirty(event)

        self._prune_stale(now)
        return new_events

    def drain_persistence_updates(self) -> list[Event]:
        """Kalici depoya yazilmasi gereken olaylari dondurup listeyi bosaltir.

        Alarm motoru disk/DB ayrintilarini bilmez. Pipeline bu metotla yalnizca
        olusan veya durumu degisen olaylari alir ve uygun writer'a yollar.
        """
        updates = list(self._dirty_events.values())
        self._dirty_events.clear()
        return updates

    def restore_active_events(self, events: Sequence[Event], now: float) -> int:
        """Onceki oturumdan kalan aktif olaylarin cooldown durumunu geri yukler.

        Yalnizca track'e bagli olmayan olaylar (`track_ids=()`: VEHICLE,
        SMOKE_FIRE, UNATTENDED, hacim tabanli FIGHT) geri yuklenir; track
        ID'leri oturuma ozel oldugundan digerleri yeniden eslesemez. Durum
        hala acik (YENI/INCELENIYOR) ve son gorulmesi `cooldown_s` icinde
        olmalidir. Boylece yeniden baslatma ayni durum icin ikinci bir olay
        acmaz; gelen adaylar mevcut olayi gunceller. Geri yuklenen sayiyi
        dondurur."""
        restored = 0
        open_statuses = {EventStatus.NEW, EventStatus.UNDER_REVIEW}
        for event in events:
            if event.track_ids or event.status not in open_statuses:
                continue
            if now - event.last_seen_at > self._cooldown_s:
                continue
            key: Key = (event.camera_id, event.event_type, event.zone_name, frozenset())
            if key in self._states:
                continue
            rule = self._rule_for(event.event_type)
            self._states[key] = _TrackingState(
                window=deque([True] * rule.confirm_n),
                event=event,
                last_candidate_at=event.last_seen_at,
                first_candidate_at=event.started_at,
            )
            self._all_events[event.id] = event
            self._next_id = max(self._next_id, event.id + 1)
            restored += 1
        return restored

    def _rule_for(self, event_type: EventType) -> ConfirmRule:
        return self._per_type.get(event_type, self._default_rule)

    def _is_confirmed(self, state: _TrackingState, event_type: EventType, now: float) -> bool:
        rule = self._rule_for(event_type)
        if sum(state.window) < rule.confirm_k:
            return False
        first = state.first_candidate_at if state.first_candidate_at is not None else now
        return (now - first) >= rule.min_duration_s

    def _create_event(self, candidate: EventCandidate, now: float) -> Event:
        event = Event(
            id=self._next_id,
            event_type=candidate.event_type,
            severity=candidate.severity,
            status=EventStatus.NEW,
            score=candidate.score,
            camera_id=candidate.camera_id,
            track_ids=candidate.track_ids,
            started_at=now,
            last_seen_at=now,
            zone_name=candidate.zone_name,
            details=dict(candidate.details),
        )
        self._next_id += 1
        self._all_events[event.id] = event
        return event

    def _mark_dirty(self, event: Event) -> None:
        self._dirty_events[event.event_key] = event

    def _prune_stale(self, now: float) -> None:
        """`cooldown_s`den uzun suredir hic aday gelmeyen key'lerin
        takibini durdurur: boylece ayni durum kisa bir aradan sonra tekrar
        olusursa ayni Event guncellenmez (yeni bir k-of-n dongusu baslar).
        `Event` kaydi (`_all_events`) silinmez; sadece aktif takip biter."""
        stale = [
            key
            for key, state in self._states.items()
            if state.last_candidate_at is not None
            and (now - state.last_candidate_at) > self._cooldown_s
        ]
        for key in stale:
            state = self._states.pop(key)
            if state.event is not None and state.event.ended_at is None:
                # Olayin son goruldugu an, cooldown'un bittigi an degil son
                # aday zamanidir. Bu, raporlarda gercek olay suresini korur.
                state.event.ended_at = state.last_candidate_at
                self._mark_dirty(state.event)

    def check_timeouts(self, now: float) -> list[Event]:
        """`timeout_min` icinde kimse bakmayan YENI olaylari ZAMAN_ASIMI'na
        gecirir. Kayit silinmez."""
        timed_out = []
        for event in self._all_events.values():
            if event.status == EventStatus.NEW and (now - event.started_at) > self._timeout_s:
                apply_transition(event, EventStatus.TIMED_OUT)
                timed_out.append(event)
        return timed_out

    def get_event(self, event_id: int) -> Event | None:
        return self._all_events.get(event_id)
