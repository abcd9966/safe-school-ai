"""WEAPON olay duzeyi recall testi: egitimde KULLANILMAMIS silahli video bolumleri.

Kaynak: CCTV mock attack kare dizileri (`hf_mock_attack/images` +
`labels`, YOLO etiketli, 1080p). `configs/weapon_holdout_segments.txt`
dosyasindaki bolumler `split_handcrop_dataset.py --holdout` ve
`mine_hand_crop_dataset.py --exclude-groups` ile egitimden ve val'den
cikarilir; burada videoya cevrilip gercek `Pipeline`'dan gecirilir.

Olay tanimi: etiketli (silah gorunen) karelerin ardisik kosulari; aralari
`--merge-gap-s`'den kisa kosular birlestirilir. Bir olay, baslangicindan
`--pre-s` once ile bitisinden `--post-s` sonrasi arasinda baslayan bir WEAPON
alarmi varsa yakalanmis sayilir (gecikme = alarm - olay baslangici). Bu
pencerelerin disinda baslayan alarmlar yanlis alarmdir.

Kare hizi: bolum adindaki `FromHH-MM-SSToHH-MM-SS` araligi tum bolumu
kapsiyorsa kare sayisi / sure, aksi halde `--default-fps`.

    python scripts/evaluate_weapon_positive_videos.py \\
        --weights runs/weapon_crop_full/best.pt --conf 0.36 \\
        --output outputs/weapon_pos_holdout
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

try:  # `python scripts/...` ile calisirken scripts/ sys.path'tedir; testlerde paket
    from evaluate_weapon_negative_videos import write_eval_config
except ImportError:
    from scripts.evaluate_weapon_negative_videos import write_eval_config

from safeschool.config import SourceConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import Pipeline

_TIME_RANGE = re.compile(r"From(\d\d)-(\d\d)-(\d\d)To(\d\d)-(\d\d)-(\d\d)(?:-Guns)?_x264$")


@dataclass(frozen=True)
class GtEvent:
    start_s: float
    end_s: float


def segment_fps(segment: str, n_frames: int, default_fps: float) -> float:
    """Bolum adi tum araligi kapsiyorsa (alt `Segment_N` yoksa) gercek kare hizi."""
    m = _TIME_RANGE.search(segment)
    if not m:
        return default_fps
    h1, m1, s1, h2, m2, s2 = (int(x) for x in m.groups())
    duration = (h2 * 3600 + m2 * 60 + s2) - (h1 * 3600 + m1 * 60 + s1)
    return n_frames / duration if duration > 0 else default_fps


def gt_events(positive: list[bool], fps: float, merge_gap_s: float) -> list[GtEvent]:
    """Pozitif kare bayraklarindan (aralari kisa olanlar birlesik) olay listesi."""
    runs: list[list[int]] = []
    for i, flag in enumerate(positive):
        if not flag:
            continue
        if runs and (i - runs[-1][1]) / fps <= merge_gap_s:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [GtEvent(a / fps, (b + 1) / fps) for a, b in runs]


def build_video(
    frames_dir: Path, segment: str, out: Path, default_fps: float
) -> tuple[Path, float, list[bool]]:
    """Bolumun karelerini sirali mp4'e yazar; (yol, fps, kare-pozitif bayraklari)."""
    images = frames_dir / "images"
    labels = frames_dir / "labels"
    pattern = re.compile(rf"mockattack_{re.escape(segment)}_frame_(\d+)\.jpg$")
    frames = sorted(
        (int(m.group(1)), p) for p in images.iterdir() if (m := pattern.match(p.name))
    )
    if not frames:
        raise SystemExit(f"Bolum karesi bulunamadi: {segment}")
    positive = []
    for _, p in frames:
        lbl = labels / f"{p.stem}.txt"
        positive.append(lbl.is_file() and lbl.stat().st_size > 0)
    fps = segment_fps(segment, len(frames), default_fps)
    video = out / "videos" / f"{segment}.mp4"
    if not video.exists():
        video.parent.mkdir(parents=True, exist_ok=True)
        first = cv2.imread(str(frames[0][1]))
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _, p in frames:
            writer.write(cv2.imread(str(p)))
        writer.release()
    return video, fps, positive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--conf", type=float, default=0.36)
    parser.add_argument("--holdout", default="configs/weapon_holdout_segments.txt")
    parser.add_argument("--frames-dir", default="data/raw/weapon_datasets_local/hf_mock_attack")
    parser.add_argument("--output", default="outputs/weapon_pos_holdout")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-fps", type=int, default=15)
    parser.add_argument("--default-fps", type=float, default=3.5)
    parser.add_argument("--merge-gap-s", type=float, default=2.0)
    parser.add_argument("--pre-s", type=float, default=0.5)
    parser.add_argument("--post-s", type=float, default=2.0)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging("WARNING")
    config_path, camera_id = write_eval_config(
        Path(args.config), out, args.weights, args.conf, args.max_fps, args.overrides
    )
    config = load_config(str(config_path))
    segments = [
        ln.strip().removeprefix("cam:")
        for ln in Path(args.holdout).read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]

    total_events = caught = false_alarms = 0
    latencies: list[float] = []
    total_s = 0.0
    with (out / "per_event.csv").open("w", newline="", encoding="utf-8") as fe, \
            (out / "alarms.csv").open("w", newline="", encoding="utf-8") as fa:
        we, wa = csv.writer(fe), csv.writer(fa)
        we.writerow(["segment", "start_s", "end_s", "caught", "latency_s"])
        wa.writerow(["segment", "t_s", "score", "matched", "details"])
        for segment in segments:
            video, fps, positive = build_video(
                Path(args.frames_dir), segment, out, args.default_fps
            )
            events_gt = gt_events(positive, fps, args.merge_gap_s)
            pipeline = Pipeline.from_config(
                config=config,
                source=SourceConfig(id=camera_id, uri=str(video), max_fps=args.max_fps),
                db_path=str(out / "db" / f"{segment}.db"),
                snapshot_dir=str(out / "snaps" / segment),
            )
            started = time.monotonic()
            events = pipeline.run()
            elapsed = time.monotonic() - started
            first = pipeline.first_frame_timestamp or 0.0
            alarm_ts = sorted(
                ((e.started_at - first, e) for e in events if e.event_type.value == "WEAPON"),
                key=lambda item: item[0],
            )
            total_s += len(positive) / fps
            matched_alarms: set[int] = set()
            caught_before = caught
            for gt in events_gt:
                hits = [
                    (i, t) for i, (t, _) in enumerate(alarm_ts)
                    if gt.start_s - args.pre_s <= t <= gt.end_s + args.post_s
                ]
                total_events += 1
                if hits:
                    caught += 1
                    latency = max(hits[0][1] - gt.start_s, 0.0)
                    latencies.append(latency)
                    matched_alarms.update(i for i, _ in hits)
                we.writerow([segment, round(gt.start_s, 2), round(gt.end_s, 2), bool(hits),
                             round(latency, 2) if hits else ""])
            for i, (t, e) in enumerate(alarm_ts):
                matched = i in matched_alarms
                false_alarms += not matched
                wa.writerow([segment, round(t, 2), round(e.score, 3), matched, e.details])
            n_caught = caught - caught_before
            print(f"{segment}: fps {fps:.2f}, {len(positive)} kare, olay {n_caught}/"
                  f"{len(events_gt)}, alarm {len(alarm_ts)} ({elapsed:.0f} sn)", flush=True)

    recall = caught / total_events if total_events else 0.0
    median_latency = sorted(latencies)[len(latencies) // 2] if latencies else float("nan")
    print(f"OLAY RECALL: {caught}/{total_events} = %{100 * recall:.1f} | "
          f"ortanca gecikme {median_latency:.2f} sn | olay disi alarm {false_alarms} "
          f"({total_s / 60:.1f} dk video)")


if __name__ == "__main__":
    main()
