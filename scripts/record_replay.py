"""Videodan replay kaydi uretir (anonim iskelet akisi + altin olay listesi).

Video `max_fps`'e video zamaniyla orneklenir (beklemesiz, deterministik);
poz + ByteTrack bir kez calisir, yalnizca bbox ve keypoint'ler kaydedilir.
Altin sonuc, kaydin o anki config ile yeniden oynatilmasindan elde edilir:
dedektor/config degisikligi bilincli yapildiysa `--regolden` ile guncellenir.

    python scripts/record_replay.py --video data/samples/fall.mp4 --name fall_demo \\
        --config configs/demo.yaml --camera bahce_1
    python scripts/record_replay.py --regolden            # tum kayitlarin altinini yenile
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import ultralytics

from safeschool.config import load_config
from safeschool.ingest.video_source import VideoSource
from safeschool.logging_setup import setup_logging
from safeschool.replay import (
    FIXTURE_SUFFIX,
    RecordedFrame,
    ReplayFixture,
    list_fixtures,
    load_fixture,
    replay_events,
    save_fixture,
)
from safeschool.vision.tracker import PoseTracker

logger = logging.getLogger(__name__)


def record(args: argparse.Namespace) -> Path:
    config = load_config(args.config)
    camera_id = args.camera or config.sources[0].id
    tracker = PoseTracker(
        weights=config.model.pose_weights, conf=config.model.conf, device=args.device
    )
    source = VideoSource(args.video, max_fps=args.max_fps, realtime=False)
    frames: list[RecordedFrame] = []
    width = height = 0
    source.start()
    try:
        while True:
            frame = source.read(timeout=2.0)
            if frame is None:
                if source.ended:
                    break
                continue
            height, width = frame.image.shape[:2]
            frames.append(
                RecordedFrame(frame.index, frame.timestamp,
                              tracker.track(frame.image, frame.timestamp, frame.index))
            )
    finally:
        source.stop()
    fixture = ReplayFixture(
        name=args.name,
        meta={
            "video": str(args.video).replace("\\", "/"),
            "config": str(args.config).replace("\\", "/"),
            "camera_id": camera_id,
            "max_fps": args.max_fps,
            "pose_weights": config.model.pose_weights,
            "pose_conf": config.model.conf,
            "ultralytics": ultralytics.__version__,
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": args.note or "",
        },
        width=width,
        height=height,
        frames=frames,
        golden=[],
    )
    fixture.golden = fixture.golden_from(replay_events(fixture))
    path = Path(args.out_dir) / f"{args.name}{FIXTURE_SUFFIX}"
    save_fixture(path, fixture)
    logger.info("%s: %d kare, altin olaylar: %s", path, len(frames),
                [(g.event_type, g.started_at) for g in fixture.golden])
    return path


def regolden(out_dir: Path) -> None:
    for path in list_fixtures(out_dir):
        fixture = load_fixture(path)
        before = fixture.golden
        fixture.golden = fixture.golden_from(replay_events(fixture))
        save_fixture(path, fixture)
        logger.info("%s: %d -> %d olay %s", path.name, len(before), len(fixture.golden),
                    [(g.event_type, g.started_at) for g in fixture.golden])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video")
    ap.add_argument("--name")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--max-fps", type=float, default=15.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-dir", default="data/replay")
    ap.add_argument("--note", default=None, help="Kayit hakkinda aciklama (beklenen davranis)")
    ap.add_argument("--regolden", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)
    if args.regolden:
        regolden(Path(args.out_dir))
        return 0
    if not args.video or not args.name:
        raise SystemExit("--video ve --name gerekli (veya --regolden)")
    record(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
