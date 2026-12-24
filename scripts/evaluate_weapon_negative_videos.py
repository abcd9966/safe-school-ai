"""WEAPON olay duzeyi yanlis alarm testi: silah ICERMEYEN gercek videolar.

Her video gercek `Pipeline`'dan gecer (poz -> el kirpintisi -> silah
dedektoru -> k-of-n dogrulama -> AlertManager). Olusan her WEAPON olayi
yanlis alarmdir; sonuc saatlik yanlis alarm oranidir (CLAUDE.md Bolum 2.1
hedefi: kamera basina gunde en fazla 1).

Test videolari silah modelinin egitiminde KULLANILMAMIS olmalidir; aksi halde
sonuc iyimser cikar. Ornek (RWF-2000 NonFight, egitimde yok):

    python scripts/evaluate_weapon_negative_videos.py \\
        --weights runs/weapon_crop_full/best.pt --conf 0.36 \\
        --videos data/raw/rwf2000/val/NonFight --output outputs/weapon_neg_val

Yarida kalirsa ayni komutla kaldigi yerden devam eder.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import yaml

from safeschool.config import SourceConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import Pipeline

_VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv"}


def write_eval_config(
    base: Path, out: Path, weights: str, conf: float, max_fps: int
) -> tuple[Path, str]:
    raw = yaml.safe_load(base.read_text(encoding="utf-8"))
    camera_id = raw["sources"][0]["id"]
    raw["sources"] = [{"id": camera_id, "uri": "0", "max_fps": max_fps}]
    weapon = raw["detectors"]["weapon"]
    weapon["model_weights"] = weights
    weapon["conf"] = conf
    weapon["enabled_cameras"] = [camera_id]
    path = out / "weapon_eval.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path, camera_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--conf", type=float, default=0.36)
    parser.add_argument("--videos", nargs="+", required=True, help="video klasorleri")
    parser.add_argument("--output", default="outputs/weapon_neg")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-fps", type=int, default=15)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging("WARNING")
    config_path, camera_id = write_eval_config(
        Path(args.config), out, args.weights, args.conf, args.max_fps
    )
    config = load_config(str(config_path))
    videos = sorted(
        v for d in args.videos for v in Path(d).iterdir() if v.suffix.lower() in _VIDEO_SUFFIXES
    )

    per_video = out / "per_video.csv"
    done: set[str] = set()
    if per_video.exists():
        with per_video.open(encoding="utf-8") as f:
            done = {row["video"] for row in csv.DictReader(f)}
    new_file = not per_video.exists()
    with per_video.open("a", newline="", encoding="utf-8") as fv, \
            (out / "alarms.csv").open("a", newline="", encoding="utf-8") as fa:
        wv, wa = csv.writer(fv), csv.writer(fa)
        if new_file:
            wv.writerow(["video", "duration_s", "frames", "weapon_alarms", "fps"])
            wa.writerow(["video", "t_s", "score", "details"])
        for index, video in enumerate(videos, 1):
            if str(video) in done:
                continue
            pipeline = Pipeline.from_config(
                config=config,
                source=SourceConfig(id=camera_id, uri=str(video), max_fps=args.max_fps),
                db_path=str(out / "db" / f"{video.stem}.db"),
                snapshot_dir=str(out / "snaps" / video.stem),
            )
            started = time.monotonic()
            events = pipeline.run()
            elapsed = time.monotonic() - started
            first = pipeline.first_frame_timestamp or 0.0
            last = pipeline.last_frame_timestamp or first
            weapons = [e for e in events if e.event_type.value == "WEAPON"]
            for event in weapons:
                wa.writerow([str(video), round(event.started_at - first, 2),
                             round(event.score, 3), event.details])
            fps = pipeline.frames_processed / elapsed if elapsed > 0 else 0.0
            wv.writerow([str(video), round(last - first, 2), pipeline.frames_processed,
                         len(weapons), round(fps, 1)])
            fv.flush()
            fa.flush()
            print(f"[{index}/{len(videos)}] {video.name}: weapon={len(weapons)}", flush=True)

    with per_video.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hours = sum(float(r["duration_s"]) for r in rows) / 3600
    alarms = sum(int(r["weapon_alarms"]) for r in rows)
    with_alarm = sum(1 for r in rows if int(r["weapon_alarms"]) > 0)
    rate = alarms / hours if hours > 0 else 0.0
    print(f"{len(rows)} video, {hours * 60:.1f} dk, {alarms} WEAPON alarmi "
          f"({with_alarm} videoda), saatte {rate:.1f} yanlis alarm")


if __name__ == "__main__":
    main()
