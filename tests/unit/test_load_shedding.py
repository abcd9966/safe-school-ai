"""Yuk altinda oncelik politikasi: hayati moduller korunur, digerleri seyreklesir."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import EventCandidate, EventType
from safeschool.analysis.runtime import FrameContext, LoadGovernor, SheddableProducer
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import (
    PROTECTED_EVENT_TYPES,
    LoadSheddingConfig,
    SourceConfig,
    load_config,
)
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import (
    PRODUCER_EVENT_TYPES,
    Pipeline,
    build_load_governor,
    is_sheddable,
)
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository


def _ctx(t: float) -> FrameContext:
    return FrameContext(
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        observations=[],
        tracks={},
        camera_id="kamera",
        timestamp=t,
        frame_index=int(t * 10),
    )


def test_governor_enters_and_exits_with_hysteresis() -> None:
    governor = LoadGovernor(
        frame_budget_ms=100.0, enter_ratio=1.0, exit_ratio=0.7,
        enter_after_s=1.0, exit_after_s=2.0, ema_alpha=1.0,
    )
    assert governor.observe(150.0, now=0.0) is False  # asim basladi, sure dolmadi
    assert governor.shedding is False
    assert governor.observe(150.0, now=1.0) is True
    assert governor.shedding is True
    # Butcenin altinda ama cikis esiginin ustunde: durum degismez.
    governor.observe(80.0, now=2.0)
    governor.observe(80.0, now=10.0)
    assert governor.shedding is True
    governor.observe(50.0, now=11.0)
    assert governor.observe(50.0, now=13.0) is True
    assert governor.shedding is False


def test_governor_resets_timer_when_load_drops_briefly() -> None:
    governor = LoadGovernor(100.0, enter_after_s=1.0, ema_alpha=1.0)
    governor.observe(150.0, now=0.0)
    governor.observe(50.0, now=0.5)  # kisa dusus: sayac sifirlanir
    governor.observe(150.0, now=0.9)
    assert governor.observe(150.0, now=1.5) is False
    assert governor.observe(150.0, now=2.0) is True


def test_governor_disabled_without_budget() -> None:
    governor = LoadGovernor(frame_budget_ms=None, enter_after_s=0.0)
    for t in range(5):
        governor.observe(10_000.0, now=float(t))
    assert governor.shedding is False
    assert governor.load_ratio is None


class _Counting:
    name = "vehicle"

    def __init__(self) -> None:
        self.calls = 0

    def analyze(self, context: FrameContext) -> list[EventCandidate]:
        self.calls += 1
        return []


def test_sheddable_producer_runs_every_nth_frame_only_while_shedding() -> None:
    governor = LoadGovernor(100.0, enter_after_s=0.0, exit_after_s=0.0, ema_alpha=1.0)
    inner = _Counting()
    producer = SheddableProducer(inner, governor, slowdown_factor=4)
    for t in range(4):
        producer.analyze(_ctx(t))
    assert inner.calls == 4  # normal yuk: her kare

    governor.observe(500.0, now=10.0)
    assert governor.shedding
    for t in range(8):
        producer.analyze(_ctx(20 + t))
    assert inner.calls == 4 + 2  # 8 karede 2 kez
    assert producer.skipped_total == 6

    governor.observe(10.0, now=30.0)
    assert not governor.shedding
    producer.analyze(_ctx(31))
    producer.analyze(_ctx(32))
    assert inner.calls == 8


def test_config_rejects_shedding_protected_event_types() -> None:
    for protected in PROTECTED_EVENT_TYPES:
        with pytest.raises(ValueError, match="seyreklestirilemez"):
            LoadSheddingConfig(sheddable=[EventType.VEHICLE, protected])


def test_default_policy_matches_user_decision() -> None:
    config = load_config("configs/default.yaml")
    assert set(config.load_shedding.sheddable) == {
        EventType.VEHICLE, EventType.UNATTENDED, EventType.CROWD
    }
    assert {
        EventType.FALL, EventType.IMMOBILE, EventType.FIGHT, EventType.WEAPON,
        EventType.SMOKE_FIRE,
    } <= PROTECTED_EVENT_TYPES


def test_only_fully_sheddable_producers_are_wrapped() -> None:
    sheddable = frozenset({EventType.VEHICLE, EventType.UNATTENDED, EventType.CROWD})
    assert is_sheddable("vehicle", sheddable)
    assert is_sheddable("CrowdDetector", sheddable)
    assert not is_sheddable("FallDetector", sheddable)
    assert not is_sheddable("FightDetector", sheddable)
    assert not is_sheddable("weapon", sheddable)
    assert not is_sheddable("smoke_fire", sheddable)
    # FallDetector hem FALL hem IMMOBILE uretir; IMMOBILE listede olmasa bile korunur.
    assert not is_sheddable("FallDetector", frozenset({EventType.FALL}))
    assert not is_sheddable("BilinmeyenUretici", sheddable)  # bilinmeyen = korunur
    assert set().union(*PRODUCER_EVENT_TYPES.values()) == set(EventType)


def test_no_governor_for_deterministic_replay() -> None:
    config = load_config("configs/default.yaml")
    source = SourceConfig(id="kamera", uri="video.mp4", max_fps=10)
    assert build_load_governor(config, source, realtime=False) is None
    governor = build_load_governor(config, source, realtime=True)
    assert governor is not None


class _Source:
    def __init__(self, n: int) -> None:
        self._frames = iter(
            Frame(image=np.zeros((2, 2, 3), dtype=np.uint8), timestamp=i * 0.1, index=i)
            for i in range(n)
        )
        self.ended = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read(self, timeout: float = 1.0) -> Frame | None:
        try:
            return next(self._frames)
        except StopIteration:
            self.ended = True
            return None


class _SlowTracker:
    """Her kare 30 ms surer; 10 FPS (100 ms) butcede oran 0.3 -> asiri yuk yok."""

    def track(self, image, timestamp, frame_index):  # noqa: ANN001
        return []


class _Probe:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def evaluate(self, tracks, camera_id, now):  # noqa: ANN001
        self.calls += 1
        return []


def test_pipeline_sheds_only_sheddable_detectors_under_load(tmp_path: Path) -> None:
    crowd = _Probe("crowd")
    fall = _Probe("fall")
    crowd.__class__ = type("CrowdDetector", (_Probe,), {})
    fall.__class__ = type("FallDetector", (_Probe,), {})
    governor = LoadGovernor(frame_budget_ms=0.001, enter_after_s=0.0, exit_after_s=99.0)
    pipeline = Pipeline(
        video_source=_Source(40),
        tracker=_SlowTracker(),
        track_buffer=TrackBuffer(window_seconds=5.0),
        detectors=[crowd, fall],  # type: ignore[list-item]
        alert_manager=AlertManager(confirm_k=1, confirm_n=1, cooldown_s=1.0, timeout_min=1.0),
        repository=Repository(create_session_factory(str(tmp_path / "s.db"))),
        camera_id="kamera",
        snapshot_dir=tmp_path / "snap",
        load_governor=governor,
        sheddable=frozenset({EventType.CROWD}),
        slowdown_factor=4,
        runtime_status_interval_s=0.0,
    )
    pipeline.run()
    assert fall.calls == 40  # hayati modul her karede
    assert crowd.calls < 15  # ilk kareden sonra her 4 karede bir
    status = pipeline.repository.list_runtime_statuses()[0]
    assert status.load_shedding_active is True
    assert status.processing_ms is not None
