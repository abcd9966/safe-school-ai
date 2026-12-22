"""Replay regresyonu: kayitli gercek-video iskelet akislari tam analiz yolundan
gecer ve kayittaki altin olay listesiyle karsilastirilir.

Kayitlar `data/replay/` altindadir (veri git'e girmez, Bolum 10); yoksa testler
atlanir. Dedektor veya config degisikligi bilincli ise altin sonuclar
`python scripts/record_replay.py --regolden` ile yenilenir ve fark gozden gecirilir.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from safeschool.alerts.models import Event as DomainEvent
from safeschool.alerts.models import EventStatus, EventType, Severity
from safeschool.config import SourceConfig, load_config
from safeschool.pipeline import Pipeline
from safeschool.replay import (
    GoldenEvent,
    ReplayFixture,
    compare_to_golden,
    list_fixtures,
    load_fixture,
    replay_events,
    save_fixture,
)
from safeschool.vision.pose_detector import BoundingBox, Keypoint, PersonObservation

REPLAY_DIR = Path("data/replay")
FIXTURES = list_fixtures(REPLAY_DIR)
# Replay deterministiktir; tolerans yalnizca platformlar arasi kayan nokta icin.
REPLAY_TOLERANCE_S = 0.25
# Gercek model yolu (GPU/CPU farki, ByteTrack) icin daha genis tolerans.
MODEL_TOLERANCE_S = 1.0


@pytest.mark.skipif(not FIXTURES, reason="data/replay altinda kayit yok")
@pytest.mark.parametrize("path", FIXTURES, ids=[p.name.split(".")[0] for p in FIXTURES])
def test_replay_matches_golden_events(path: Path) -> None:
    fixture = load_fixture(path)
    produced = fixture.golden_from(replay_events(fixture))
    problems = compare_to_golden(produced, fixture.golden, REPLAY_TOLERANCE_S)
    assert not problems, f"{fixture.name} ({fixture.meta.get('note', '')}): {problems}"


_FALL_FIXTURE = REPLAY_DIR / "fall_demo.replay.json.gz"


@pytest.mark.skipif(
    not _FALL_FIXTURE.is_file() or not Path("yolo11n-pose.pt").is_file(),
    reason="fall_demo kaydi veya poz agirligi yok",
)
def test_full_model_path_reproduces_recorded_events(tmp_path: Path) -> None:
    """Videodan baslayan gercek yol (VideoSource PTS + YOLO + ByteTrack + analiz)
    kayittaki olaylari yeniden uretir."""
    fixture = load_fixture(_FALL_FIXTURE)
    video = Path(fixture.meta["video"])
    if not video.is_file():
        pytest.skip(f"video yok: {video}")
    config = load_config(fixture.config_path)
    source = SourceConfig(
        id=fixture.camera_id, uri=str(video), max_fps=float(fixture.meta["max_fps"])
    )
    pipeline = Pipeline.from_config(
        config=config, source=source, db_path=str(tmp_path / "model.db"),
        snapshot_dir=str(tmp_path / "snap"), realtime=False,
    )
    events = pipeline.run()
    t0 = pipeline.first_frame_timestamp or 0.0
    produced = [GoldenEvent.from_event(e, t0) for e in events]
    pose_types = {g.event_type for g in fixture.golden}
    produced = [g for g in produced if g.event_type in pose_types]
    problems = compare_to_golden(produced, fixture.golden, MODEL_TOLERANCE_S)
    assert not problems, problems
    assert pipeline.frames_processed == len(fixture.frames)  # dosyada kare atlanmaz


def _obs(t: float, index: int) -> PersonObservation:
    return PersonObservation(
        track_id=7,
        bbox=BoundingBox(10.0, 20.0, 50.0, 120.0),
        keypoints=tuple(Keypoint(30.0, 20.0 + k * 5.0, 0.9) for k in range(17)),
        score=0.9,
        timestamp=t,
        frame_index=index,
        frame_width=640,
        frame_height=480,
    )


def test_fixture_roundtrip_and_comparison(tmp_path: Path) -> None:
    fixture = ReplayFixture(
        name="kucuk",
        meta={"camera_id": "bahce_1", "config": "configs/default.yaml"},
        width=640,
        height=480,
        frames=[],
        golden=[GoldenEvent("FALL", "UYARI", 1.0)],
    )
    from safeschool.replay import RecordedFrame

    fixture.frames = [RecordedFrame(i, 100.0 + i / 15, [_obs(100.0 + i / 15, i)]) for i in range(3)]
    path = tmp_path / "kucuk.replay.json.gz"
    save_fixture(path, fixture)
    loaded = load_fixture(path)
    assert loaded.frames[2].observations[0].keypoints[16].y == pytest.approx(100.0)
    assert loaded.t0 == pytest.approx(100.0)
    assert compare_to_golden([GoldenEvent("FALL", "UYARI", 1.2)], loaded.golden, 0.25) == []
    problems = compare_to_golden(
        [GoldenEvent("FIGHT", "UYARI", 1.0)], loaded.golden, 0.25
    )
    assert problems == ["eksik: FALL/UYARI @ 1.00s", "fazla: FIGHT/UYARI @ 1.00s"]
    event = DomainEvent(
        id=1, event_type=EventType.FALL, severity=Severity.WARNING, status=EventStatus.NEW,
        score=0.9, camera_id="bahce_1", track_ids=(7,), started_at=101.5, last_seen_at=101.5,
    )
    assert loaded.golden_from([event]) == [GoldenEvent("FALL", "UYARI", 1.5)]
