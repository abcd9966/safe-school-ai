from __future__ import annotations

import pytest

from safeschool.alerts.manager import AlertManager, apply_transition
from safeschool.alerts.models import EventCandidate, EventStatus, EventType, Severity

CONFIRM_K = 3
CONFIRM_N = 5
COOLDOWN_S = 30.0
TIMEOUT_MIN = 15.0


def _candidate(
    event_type: EventType = EventType.FALL,
    camera_id: str = "bahce_1",
    track_ids: tuple[int, ...] = (1,),
    score: float = 1.0,
    zone_name: str | None = None,
    severity: Severity = Severity.WARNING,
) -> EventCandidate:
    return EventCandidate(
        event_type=event_type,
        severity=severity,
        score=score,
        camera_id=camera_id,
        track_ids=track_ids,
        timestamp=0.0,
        zone_name=zone_name,
    )


def _make_manager(**overrides: float) -> AlertManager:
    params = {
        "confirm_k": CONFIRM_K,
        "confirm_n": CONFIRM_N,
        "cooldown_s": COOLDOWN_S,
        "timeout_min": TIMEOUT_MIN,
    }
    params.update(overrides)
    return AlertManager(**params)


def test_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        _make_manager(confirm_k=6)  # k > n
    with pytest.raises(ValueError):
        _make_manager(confirm_k=0)
    with pytest.raises(ValueError):
        _make_manager(cooldown_s=-1)
    with pytest.raises(ValueError):
        _make_manager(timeout_min=0)


def test_single_tick_noise_does_not_create_event() -> None:
    manager = _make_manager()
    new_events = manager.process([_candidate()], now=0.0)
    assert new_events == []


def test_sustained_candidate_creates_event_after_k_ticks() -> None:
    manager = _make_manager()
    created: list = []
    for tick in range(CONFIRM_K):
        created = manager.process([_candidate()], now=float(tick))

    assert len(created) == 1
    event = created[0]
    assert event.status == EventStatus.NEW
    assert event.event_type == EventType.FALL
    assert event.track_ids == (1,)


def test_event_not_recreated_while_still_active() -> None:
    manager = _make_manager()
    for tick in range(CONFIRM_K):
        manager.process([_candidate()], now=float(tick))

    # Olay zaten acikken ayni key icin yeni aday gelmeye devam ediyor;
    # tekrar bir Event olusturulmamali, sadece mevcutu guncellenmeli.
    new_events = manager.process([_candidate(score=0.8)], now=float(CONFIRM_K))
    assert new_events == []


def test_cooldown_suppresses_new_event_for_brief_gap() -> None:
    manager = _make_manager(cooldown_s=5.0)
    for tick in range(CONFIRM_K):
        manager.process([_candidate()], now=float(tick))

    manager.process([], now=float(CONFIRM_K) + 1.0)  # kisa bir bosluk
    new_events = manager.process([_candidate()], now=float(CONFIRM_K) + 2.0)
    assert new_events == []  # hala cooldown icinde, ayni Event gecerli


def test_new_event_after_cooldown_expires() -> None:
    manager = _make_manager(cooldown_s=5.0)
    first_batch: list = []
    for tick in range(CONFIRM_K):
        first_batch = manager.process([_candidate()], now=float(tick))
    first_event = first_batch[0]

    manager.process([], now=100.0)  # cooldown'u acikca asan bir bosluk

    second_batch: list = []
    for tick in range(CONFIRM_K):
        second_batch = manager.process([_candidate()], now=200.0 + tick)

    assert len(second_batch) == 1
    assert second_batch[0].id != first_event.id


def test_different_tracks_get_independent_events() -> None:
    manager = _make_manager()
    for tick in range(CONFIRM_K):
        events_a = manager.process([_candidate(track_ids=(1,))], now=float(tick))
        events_b = manager.process([_candidate(track_ids=(2,))], now=float(tick))

    assert len(events_a) == 1
    assert len(events_b) == 1
    assert events_a[0].id != events_b[0].id


def test_different_zones_with_no_track_ids_get_independent_events() -> None:
    """VEHICLE gibi track_ids=() olan dedektorlerde, farkli bolgeler ayri
    olay sayilmali (ayni bolgeye dustugu icin yanlislikla birlesmemeli)."""
    manager = _make_manager()
    for tick in range(CONFIRM_K):
        events_a = manager.process(
            [_candidate(event_type=EventType.VEHICLE, track_ids=(), zone_name="giris_kapisi")],
            now=float(tick),
        )
        events_b = manager.process(
            [_candidate(event_type=EventType.VEHICLE, track_ids=(), zone_name="bahce")],
            now=float(tick),
        )

    assert len(events_a) == 1
    assert len(events_b) == 1
    assert events_a[0].id != events_b[0].id


def test_k_of_n_tolerates_occasional_misses() -> None:
    """Pencerede k=3/n=5 -> ara sira kacan bir kare (gurultu) yine de
    esigi gecebilmeli, surekli olmasi sart degil."""
    manager = _make_manager()
    present_pattern = [True, False, True, True, False]
    all_created: list = []
    for tick, present in enumerate(present_pattern):
        candidates = [_candidate()] if present else []
        all_created.extend(manager.process(candidates, now=float(tick)))

    assert len(all_created) == 1  # 4. tick'te sum([T,F,T,T])=3 >= k=3


def test_valid_transition_chain_to_confirmed() -> None:
    manager = _make_manager()
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]

    apply_transition(event, EventStatus.UNDER_REVIEW)
    apply_transition(event, EventStatus.CONFIRMED)
    assert event.status == EventStatus.CONFIRMED


def test_valid_transition_chain_to_false_alarm() -> None:
    manager = _make_manager()
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]

    apply_transition(event, EventStatus.UNDER_REVIEW)
    apply_transition(event, EventStatus.FALSE_ALARM)
    assert event.status == EventStatus.FALSE_ALARM


def test_invalid_transition_skipping_under_review_is_rejected() -> None:
    manager = _make_manager()
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]

    with pytest.raises(ValueError):
        apply_transition(event, EventStatus.CONFIRMED)


def test_invalid_transition_from_terminal_status_is_rejected() -> None:
    manager = _make_manager()
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]
    apply_transition(event, EventStatus.UNDER_REVIEW)
    apply_transition(event, EventStatus.CONFIRMED)

    with pytest.raises(ValueError):
        apply_transition(event, EventStatus.UNDER_REVIEW)


def test_check_timeouts_moves_unreviewed_event_to_timed_out() -> None:
    manager = _make_manager(timeout_min=1.0)
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]

    timed_out = manager.check_timeouts(now=event.started_at + 61.0)
    assert timed_out == [event]
    assert event.status == EventStatus.TIMED_OUT


def test_check_timeouts_does_not_affect_reviewed_event() -> None:
    manager = _make_manager(timeout_min=1.0)
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]
    apply_transition(event, EventStatus.UNDER_REVIEW)

    timed_out = manager.check_timeouts(now=event.started_at + 61.0)
    assert timed_out == []
    assert event.status == EventStatus.UNDER_REVIEW


def test_get_event_returns_stored_event() -> None:
    manager = _make_manager()
    events: list = []
    for tick in range(CONFIRM_K):
        events = manager.process([_candidate()], now=float(tick))
    event = events[0]

    assert manager.get_event(event.id) is event
    assert manager.get_event(999) is None


def test_active_event_severity_escalates_monotonically() -> None:
    manager = _make_manager()
    created: list = []
    for tick in range(CONFIRM_K):
        created = manager.process(
            [_candidate(event_type=EventType.FIGHT, track_ids=(1, 2), severity=Severity.WARNING)],
            now=float(tick),
        )
    event = created[0]
    assert event.severity == Severity.WARNING

    manager.process(
        [_candidate(event_type=EventType.FIGHT, track_ids=(1, 2), severity=Severity.CRITICAL)],
        now=float(CONFIRM_K),
    )
    assert event.severity == Severity.CRITICAL

    # Sonraki karelerde WARNING gelse bile aktif olay geriye dusmemeli
    manager.process(
        [_candidate(event_type=EventType.FIGHT, track_ids=(1, 2), severity=Severity.WARNING)],
        now=float(CONFIRM_K + 1),
    )
    assert event.severity == Severity.CRITICAL


def _per_type_manager(rules: dict) -> AlertManager:
    return AlertManager(
        confirm_k=CONFIRM_K,
        confirm_n=CONFIRM_N,
        cooldown_s=COOLDOWN_S,
        timeout_min=TIMEOUT_MIN,
        per_type=rules,
    )


def test_per_type_rule_overrides_global_k_of_n() -> None:
    from safeschool.alerts.manager import ConfirmRule

    manager = _per_type_manager({EventType.WEAPON: ConfirmRule(confirm_k=1, confirm_n=1)})

    weapon_events = manager.process([_candidate(event_type=EventType.WEAPON)], now=0.0)
    fall_events = manager.process([_candidate(event_type=EventType.FALL, track_ids=(2,))], now=0.0)

    assert len(weapon_events) == 1
    assert fall_events == []  # FALL global 3-of-5 kuralina tabi


def test_min_duration_delays_confirmation_until_sustained() -> None:
    from safeschool.alerts.manager import ConfirmRule

    manager = _per_type_manager(
        {EventType.SMOKE_FIRE: ConfirmRule(confirm_k=3, confirm_n=5, min_duration_s=2.0)}
    )
    smoke = [_candidate(event_type=EventType.SMOKE_FIRE, track_ids=())]

    created = []
    for t in (0.0, 0.1, 0.2, 1.0, 1.9):
        created += manager.process(smoke, now=t)
    assert created == []  # k-of-n gecildi ama sureklilik 2 sn'den kisa

    assert len(manager.process(smoke, now=2.0)) == 1


def test_per_type_rule_rejects_invalid_values() -> None:
    from safeschool.alerts.manager import ConfirmRule

    with pytest.raises(ValueError):
        ConfirmRule(confirm_k=4, confirm_n=2)
    with pytest.raises(ValueError):
        ConfirmRule(confirm_k=1, confirm_n=2, min_duration_s=-1.0)


def test_config_per_type_is_wired_into_alert_manager() -> None:
    from safeschool.config import load_config
    from safeschool.pipeline import build_alert_manager

    config = load_config("configs/default.yaml")
    assert EventType.SMOKE_FIRE in config.alerts.per_type
    manager = build_alert_manager(config)
    smoke = [_candidate(event_type=EventType.SMOKE_FIRE, track_ids=())]
    early = [e for t in (0.0, 0.1, 0.2) for e in manager.process(smoke, now=t)]
    assert early == []


def _open_event(track_ids: tuple[int, ...] = (), status: EventStatus = EventStatus.NEW):
    from safeschool.alerts.models import Event

    return Event(
        id=99,
        event_type=EventType.VEHICLE,
        severity=Severity.WARNING,
        status=status,
        score=0.8,
        camera_id="bahce_1",
        track_ids=track_ids,
        started_at=90.0,
        last_seen_at=95.0,
        zone_name="otopark",
    )


def test_restored_trackless_event_is_updated_not_duplicated() -> None:
    manager = _make_manager()
    assert manager.restore_active_events([_open_event()], now=100.0) == 1

    vehicle = _candidate(event_type=EventType.VEHICLE, track_ids=(), zone_name="otopark")
    created = [e for t in range(5) for e in manager.process([vehicle], now=100.0 + t)]
    assert created == []


def test_restore_skips_tracked_closed_or_stale_events() -> None:
    manager = _make_manager()
    events = [
        _open_event(track_ids=(3,)),
        _open_event(status=EventStatus.FALSE_ALARM),
    ]
    assert manager.restore_active_events(events, now=100.0) == 0
    assert manager.restore_active_events([_open_event()], now=95.0 + COOLDOWN_S + 1) == 0


# --- Kamera bazli birlestirme (alerts.merge_per_camera) ---------------------


def _fight(track_ids: tuple[int, ...], camera_id: str = "bahce_1") -> EventCandidate:
    return _candidate(event_type=EventType.FIGHT, track_ids=track_ids, camera_id=camera_id)


def _run(manager: AlertManager, ticks: list[list[EventCandidate]], start: float = 0.0) -> list:
    created = []
    for i, cands in enumerate(ticks):
        created.extend(manager.process(cands, now=start + i))
    return created


def test_merged_type_opens_one_event_for_concurrent_pairs() -> None:
    manager = _make_manager(merge_per_camera=[EventType.FIGHT])
    pairs = [_fight((1, 2)), _fight((2, 3)), _fight((3, 4))]
    created = _run(manager, [pairs] * 6)
    assert len(created) == 1
    event = created[0]
    # Tum ciftlerin kisileri tek olayda toplanir (oturum ici gecici ID'ler).
    assert set(event.track_ids) == {1, 2, 3, 4}


def test_merge_keeps_first_alarm_time() -> None:
    """Birlestirme yalnizca ikinci ve sonraki onaylari etkiler: ilk uyari aninin
    birlestirmesiz yoneticiyle ayni olmasi gerekir (FIGHT olcumu degismez)."""
    ticks = [[_fight((1, 2))], [_fight((1, 2)), _fight((3, 4))], [_fight((1, 2)), _fight((3, 4))],
             [_fight((3, 4))], [_fight((3, 4))]]
    plain = _run(_make_manager(), ticks)
    merged = _run(_make_manager(merge_per_camera=[EventType.FIGHT]), ticks)
    assert merged[0].started_at == plain[0].started_at
    assert len(plain) == 2
    assert len(merged) == 1


def test_merged_event_ends_only_when_all_candidates_stop() -> None:
    manager = _make_manager(merge_per_camera=[EventType.FIGHT], cooldown_s=2.0)
    _run(manager, [[_fight((1, 2)), _fight((3, 4))]] * 4)
    # (1,2) durur, (3,4) devam eder: olay acik kalmali.
    _run(manager, [[_fight((3, 4))]] * 4, start=4.0)
    event = manager.get_event(1)
    assert event is not None and event.ended_at is None
    # Hepsi durunca olay biter; sonraki kavga yeni olay acar.
    _run(manager, [[]] * 4, start=8.0)
    assert event.ended_at is not None
    created = _run(manager, [[_fight((7, 8))]] * 4, start=12.0)
    assert len(created) == 1 and created[0].id != event.id


def test_merge_is_per_camera_and_not_for_other_types() -> None:
    manager = _make_manager(merge_per_camera=[EventType.FIGHT])
    tick = [
        _fight((1, 2), "bahce_1"),
        _fight((1, 2), "koridor_1"),
        _candidate(EventType.FALL, track_ids=(5,)),
        _candidate(EventType.FALL, track_ids=(6,)),
    ]
    ticks = [tick] * 4
    created = _run(manager, ticks)
    fights = [e for e in created if e.event_type == EventType.FIGHT]
    falls = [e for e in created if e.event_type == EventType.FALL]
    assert {e.camera_id for e in fights} == {"bahce_1", "koridor_1"}
    assert len(falls) == 2  # FALL birlestirilmez: her kisi ayri olay
