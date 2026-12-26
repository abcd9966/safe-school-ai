"""Silahsiz gercek CCTV videolarindan WEAPON zor-negatif el kirpintisi madencisi.

NEDEN (CLAUDE.md Bolum 2.1, 2026-12-24 olay duzeyi testi): mevcut model egitimde
buyuk, net el kirpintilari gordu (ortanca ~194 px), oysa dusuk cozunurluklu
gercek CCTV'de kirpintilar ~20-90 px ve bulanik. Model bu domende hic negatif
gormedigi icin asansor dugmesi, telefon, kagit gibi seyleri "handgun" sandi
(RWF-2000 val NonFight: saatte 142 yanlis alarm).

BU SCRIPT uretimdeki yolu birebir izler: pose -> extract_hand_crops -> mevcut
weapon modeli. Silah icermeyen videolardaki her kirpinti NEGATIFtir:
  - Modelin `--hard-conf` uzerinde skor verdigi kirpintilarin TAMAMI kaydedilir
    (zor negatif: modelin bugun yanildigi ornekler).
  - Geri kalanlardan `--easy-rate` oraninda rastgele ornek kaydedilir (modelin
    kucuk/bulanik el kirpintisi domenini genel olarak ogrenmesi icin).

Kirpinti adi `<prefix>_<video_stem>_f<kare>_<side>_<10hex>` olur; split
scripti ayni videonun kirpintilarini ayni tarafa koyar.

Ornek:
    python scripts/mine_video_hard_negatives.py \\
        --videos data/raw/rwf2000/train/NonFight --exclude-every 5 \\
        --videos data/raw/rwf2000/train/Fight \\
        --weights runs/weapon_crop_full/best.pt \\
        --out data/raw/weapon_handcrops_rwfneg --device cuda
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from pathlib import Path

import cv2

from safeschool.vision.hand_crops import extract_hand_crops
from safeschool.vision.inference import YoloPredictor
from safeschool.vision.pose_detector import PoseDetector

_VIDEO_SUFFIXES = {".avi", ".mp4", ".mkv", ".mov"}


def list_videos(folder: Path, exclude_every: int) -> tuple[list[Path], list[Path]]:
    """Klasordeki videolari sirali dondurur. `exclude_every`=k>0 ise her k.
    video (indeks % k == 0) madencilikten ayrilir: bunlar esik secimi icin
    ayrilmis gelistirme (dev) videolaridir ve egitime girmez."""
    vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in _VIDEO_SUFFIXES)
    if exclude_every <= 0:
        return vids, []
    keep = [v for i, v in enumerate(vids) if i % exclude_every != 0]
    dev = [v for i, v in enumerate(vids) if i % exclude_every == 0]
    return keep, dev


def crop_name(prefix: str, video: Path, frame_idx: int, side: str, x1: int, y1: int) -> str:
    digest = hashlib.md5(f"{video}|{frame_idx}|{side}|{x1},{y1}".encode()).hexdigest()[:10]
    return f"{prefix}_{video.stem}_f{frame_idx}_{side}_{digest}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WEAPON video zor-negatif madencisi")
    p.add_argument("--videos", action="append", required=True, help="Silahsiz video klasoru")
    p.add_argument(
        "--exclude-every",
        type=int,
        default=0,
        help="Her k. videoyu dev seti olarak ayir (yalnizca ilk --videos klasorune uygulanir)",
    )
    p.add_argument("--weights", required=True, help="Mevcut weapon modeli (zor ornek skoru)")
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="rwfneg")
    p.add_argument("--pose-weights", default="yolo11n-pose.pt")
    p.add_argument("--pose-conf", type=float, default=0.4, help="model.conf ile ayni")
    p.add_argument("--keypoint-conf", type=float, default=0.3, help="model.keypoint_conf_threshold")
    p.add_argument("--crop-size-ratio", type=float, default=0.5, help="weapon.crop_size_ratio")
    p.add_argument("--frame-stride", type=int, default=5, help="Her N. kare islenir")
    p.add_argument("--hard-conf", type=float, default=0.15)
    p.add_argument(
        "--min-crop-px", type=int, default=0, help="detectors.weapon.min_crop_px ile ayni"
    )
    p.add_argument("--easy-rate", type=float, default=0.08)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Bu calistirmada en fazla N yeni video isle ve cik (0 = hepsi). Uzun "
        "kosularda sureci parcalara bolup bellek birikmesini onler; kaldigi yerden devam eder.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    done_file = out / "_processed.txt"
    done = set(done_file.read_text().splitlines()) if done_file.is_file() else set()

    videos: list[Path] = []
    dev: list[Path] = []
    for i, folder in enumerate(args.videos):
        keep, held = list_videos(Path(folder), args.exclude_every if i == 0 else 0)
        videos.extend(keep)
        dev.extend(held)
    if dev:
        (out / "dev_videos.txt").write_text("\n".join(str(v) for v in dev) + "\n")
        print(f"Dev (madencilige girmeyen) video: {len(dev)} -> {out / 'dev_videos.txt'}")

    rng = random.Random(args.seed)
    pose = PoseDetector(weights=args.pose_weights, conf=args.pose_conf, device=args.device)
    weapon = YoloPredictor(args.weights, conf=min(args.hard_conf, 0.05), device=args.device)

    scores_path = out / "crop_scores.csv"
    new_scores = not scores_path.is_file()
    n_hard = n_easy = n_seen = n_videos = 0
    with done_file.open("a", encoding="utf-8") as done_fp, scores_path.open(
        "a", newline="", encoding="utf-8"
    ) as sc_fp:
        writer = csv.writer(sc_fp)
        if new_scores:
            writer.writerow(["crop", "video", "frame", "width", "score", "label", "kind"])
        for vi, video in enumerate(videos):
            if str(video) in done:
                continue
            if args.max_videos and n_videos >= args.max_videos:
                print(f"--max-videos {args.max_videos} doldu; tekrar calistirinca devam eder.")
                break
            n_videos += 1
            cap = cv2.VideoCapture(str(video))
            frame_idx = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % args.frame_stride:
                    continue
                crops = [
                    c
                    for obs in pose.detect(frame, timestamp=0.0, frame_index=frame_idx)
                    for c in extract_hand_crops(
                        obs, frame, args.crop_size_ratio, args.keypoint_conf
                    )
                    if c.image.size and min(c.x2 - c.x1, c.y2 - c.y1) >= args.min_crop_px
                ]
                if not crops:
                    continue
                results = weapon.predict([c.image for c in crops])
                for crop, res in zip(crops, results, strict=True):
                    n_seen += 1
                    best, label = 0.0, ""
                    if res.boxes is not None and len(res.boxes):
                        j = int(res.boxes.conf.argmax())
                        best = float(res.boxes.conf[j])
                        label = res.names[int(res.boxes.cls[j])]
                    if best >= args.hard_conf:
                        kind = "hard"
                    elif rng.random() < args.easy_rate:
                        kind = "easy"
                    else:
                        continue
                    name = crop_name(args.prefix, video, frame_idx, crop.side, crop.x1, crop.y1)
                    cv2.imwrite(str(out / "images" / f"{name}.jpg"), crop.image)
                    (out / "labels" / f"{name}.txt").write_text("")
                    writer.writerow(
                        [name, video.name, frame_idx, crop.x2 - crop.x1, f"{best:.3f}", label, kind]
                    )
                    if kind == "hard":
                        n_hard += 1
                    else:
                        n_easy += 1
            cap.release()
            done_fp.write(str(video) + "\n")
            done_fp.flush()
            sc_fp.flush()
            if (vi + 1) % 50 == 0:
                print(f"  {vi + 1}/{len(videos)} video | kirpinti {n_seen} | "
                      f"zor {n_hard} / kolay {n_easy}", flush=True)

    print(f"Bitti: {n_seen} kirpinti incelendi | zor {n_hard} | kolay {n_easy} | {out}")


if __name__ == "__main__":
    main()
