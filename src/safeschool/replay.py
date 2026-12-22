"""Tekrar oynatma (replay) regresyonu: kayitli anonim iskelet akisi -> tam analiz yolu.

Bir videodan poz + ByteTrack ciktilari BIR KEZ kaydedilir (yalnizca bbox ve
17 keypoint; goruntu, yuz veya kimlik yok). Sonra bu kayit, gercek
`Pipeline` uzerinden (TrackBuffer, One-Euro, tum track tabanli dedektorler,
FIGHT dogrulayicisi, AlertManager, olay yazimi) deterministik olarak yeniden
oynatilir ve uretilen olaylar kayittaki "altin" sonucla karsilastirilir.

Kapsam: poz yolu (FALL, IMMOBILE, FIGHT, INTRUSION, CROWD, CLIMB, PANIC).
Goruntu modelleri (WEAPON, VEHICLE, UNATTENDED, SMOKE_FIRE) piksel gerektirir
ve kendi degerlendirme betikleriyle olculur.

Kayitlar `data/replay/` altindadir (Bolum 10: veri git'e girmez).
Kayit: `python scripts/record_replay.py --video ... --name ...`
Kontrol: `pytest tests/unit/test_replay_regression.py`
"""

from __future__ import annotations

import gzip
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import sessionmaker

from safeschool.alerts.models import Event
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import SafeSchoolConfig, load_config
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import (
    Pipeline,
    _track_buffer_window_seconds,
    build_alert_manager,
    build_detectors,
)
from safeschool.storage.db import create_engine_for
from safeschool.storage.repository import Repository
from safeschool.vision.pose_detector import BoundingBox, Keypoint, PersonObservation

FIXTURE_SUFFIX = ".replay.json.gz"
FIXTURE_VERSION = 1


@dataclass(frozen=True)
class RecordedFrame:
    index: int
    timestamp: float
    observations: list[PersonObservation]


@dataclass(frozen=True)
class GoldenEvent:
    event_type: str
    severity: str
    started_at: float

    @classmethod
    def from_event(cls, event: Event, t0: float = 0.0) -> GoldenEvent:
        """`started_at`, kaydin ilk karesine gore goreli saniyedir (okunur, tasinabilir)."""
        return cls(
            event.event_type.value, event.severity.value, round(event.started_at - t0, 3)
        )


@dataclass
class ReplayFixture:
    name: str
    meta: dict[str, Any]
    width: int
    height: int
    frames: list[RecordedFrame]
    golden: list[GoldenEvent]

    @property
    def config_path(self) -> str:
        return str(self.meta.get("config", "configs/default.yaml"))

    @property
    def camera_id(self) -> str:
        return str(self.meta["camera_id"])

    @property
    def t0(self) -> float:
        return self.frames[0].timestamp if self.frames else 0.0

    def golden_from(self, events: list[Event]) -> list[GoldenEvent]:
        return [GoldenEvent.from_event(e, self.t0) for e in events]


def _encode_observation(obs: PersonObservation) -> list[Any]:
    return [
        obs.track_id,
        round(obs.score, 4),
        [round(v, 2) for v in (obs.bbox.x1, obs.bbox.y1, obs.bbox.x2, obs.bbox.y2)],
        [[round(k.x, 2), round(k.y, 2), round(k.confidence, 4)] for k in obs.keypoints],
    ]


def _decode_observation(
    raw: list[Any], timestamp: float, index: int, width: int, height: int
) -> PersonObservation:
    track_id, score, bbox, keypoints = raw
    return PersonObservation(
        track_id=track_id,
        bbox=BoundingBox(*bbox),
        keypoints=tuple(Keypoint(x, y, c) for x, y, c in keypoints),
        score=score,
        timestamp=timestamp,
        frame_index=index,
        frame_width=width,
        frame_height=height,
    )


def save_fixture(path: Path, fixture: ReplayFixture) -> None:
    payload = {
        "version": FIXTURE_VERSION,
        "name": fixture.name,
        "meta": fixture.meta,
        "width": fixture.width,
        "height": fixture.height,
        "frames": [
            [f.index, round(f.timestamp, 4), [_encode_observation(o) for o in f.observations]]
            for f in fixture.frames
        ],
        "golden": [g.__dict__ for g in fixture.golden],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def load_fixture(path: Path) -> ReplayFixture:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("version") != FIXTURE_VERSION:
        raise ValueError(f"Desteklenmeyen replay surumu: {path}")
    width, height = int(payload["width"]), int(payload["height"])
    frames = [
        RecordedFrame(
            index=index,
            timestamp=timestamp,
            observations=[
                _decode_observation(raw, timestamp, index, width, height) for raw in observations
            ],
        )
        for index, timestamp, observations in payload["frames"]
    ]
    return ReplayFixture(
        name=payload["name"],
        meta=payload["meta"],
        width=width,
        height=height,
        frames=frames,
        golden=[GoldenEvent(**g) for g in payload["golden"]],
    )


def list_fixtures(directory: Path) -> list[Path]:
    return sorted(directory.glob(f"*{FIXTURE_SUFFIX}")) if directory.is_dir() else []


class _ReplaySource:
    def __init__(self, fixture: ReplayFixture) -> None:
        # Poz yolu piksele bakmaz; tek bir kucuk siyah kare paylasilir.
        image = np.zeros((min(fixture.height, 64), min(fixture.width, 64), 3), dtype=np.uint8)
        self._frames = iter(
            Frame(image=image, timestamp=f.timestamp, index=f.index) for f in fixture.frames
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


class _ReplayTracker:
    def __init__(self, fixture: ReplayFixture) -> None:
        self._by_index = {f.index: f.observations for f in fixture.frames}

    def track(
        self, image: np.ndarray, timestamp: float, frame_index: int
    ) -> list[PersonObservation]:
        return list(self._by_index.get(frame_index, []))


def replay_events(
    fixture: ReplayFixture, config: SafeSchoolConfig | None = None
) -> list[Event]:
    """Kaydi gercek Pipeline'dan gecirir ve olusan olaylari dondurur."""
    config = config or load_config(fixture.config_path)
    with tempfile.TemporaryDirectory(prefix="safeschool-replay-") as tmp:
        engine = create_engine_for(str(Path(tmp) / "replay.db"))
        pipeline = Pipeline(
            video_source=_ReplaySource(fixture),
            tracker=_ReplayTracker(fixture),
            track_buffer=TrackBuffer(
                window_seconds=_track_buffer_window_seconds(config),
                smooth_keypoints=config.model.smooth_keypoints,
                min_cutoff=config.model.smooth_min_cutoff,
                beta=config.model.smooth_beta,
                min_confidence=config.model.keypoint_conf_threshold,
            ),
            detectors=build_detectors(config, fixture.camera_id),
            alert_manager=build_alert_manager(config),
            repository=Repository(sessionmaker(bind=engine)),
            camera_id=fixture.camera_id,
            snapshot_dir=Path(tmp) / "snapshots",
        )
        try:
            return pipeline.run()  # run() sonunda yazici kapanir (DB yazimi biter)
        finally:
            engine.dispose()  # Windows: acik SQLite dosyasi gecici klasorun silinmesini engeller


def compare_to_golden(
    produced: list[GoldenEvent], golden: list[GoldenEvent], tolerance_s: float
) -> list[str]:
    """Farklari insan okunur listeler; bos liste = regresyon yok."""
    produced = sorted(produced, key=lambda g: g.started_at)
    expected = sorted(golden, key=lambda g: g.started_at)
    problems: list[str] = []
    unmatched = list(produced)
    for want in expected:
        match = next(
            (
                got
                for got in unmatched
                if got.event_type == want.event_type
                and got.severity == want.severity
                and abs(got.started_at - want.started_at) <= tolerance_s
            ),
            None,
        )
        if match is None:
            problems.append(
                f"eksik: {want.event_type}/{want.severity} @ {want.started_at:.2f}s"
            )
        else:
            unmatched.remove(match)
    problems.extend(
        f"fazla: {got.event_type}/{got.severity} @ {got.started_at:.2f}s" for got in unmatched
    )
    return problems
