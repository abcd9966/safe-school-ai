"""SMOKE_FIRE zor-negatif degerlendirmesi (CLAUDE.md Bolum 12.1, sira 5).

FASDD test seti uzerindeki sonuc (R %97 / FP %0,5) zor negatifleri icermez.
Bu script buhar, toz, gun batimi, kirmizi kiyafet/arac gibi DUMAN/ALEV
ICERMEYEN goruntu ve videolarda modelin ne kadar yanlis alarm urettigini
olcer. Klasor yapisi (her alt klasor bir kategori, raporda ayri gosterilir):

    data/hard_negatives_smoke/
        buhar/        *.jpg | *.png | *.mp4 | *.avi ...
        toz/
        gun_batimi/
        kirmizi_kiyafet/
        kirmizi_arac/

Iki duzeyde sonuc verir:
  - Kare duzeyi: esik basina, en yuksek guveni esigi gecen kare orani.
  - Olay duzeyi (yalnizca videolar): pipeline'in gercek zamansal dogrulamasi
    (config'teki alerts + alerts.per_type.SMOKE_FIRE) ile kac olay acilirdi,
    video-saat basina yanlis alarm.

Ornek:
    python scripts/evaluate_smoke_fire_hard_negatives.py \\
        --root data/hard_negatives_smoke \\
        --weights "results (1)/runs/smoke_fire_m_v2/weights/best.pt" --device cuda
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.config import SafeSchoolConfig, load_config
from safeschool.pipeline import build_alert_manager

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
_SECONDS_PER_HOUR = 3600.0
_CAMERA_ID = "hard_negative_eval"

MaxConfFn = Callable[[np.ndarray], float]


@dataclass
class CategoryResult:
    name: str
    frame_confs: list[float] = field(default_factory=list)
    video_seconds: float = 0.0
    video_events: int = 0
    videos: int = 0
    images: int = 0

    def frame_fp_rate(self, threshold: float) -> float:
        if not self.frame_confs:
            return 0.0
        return sum(c >= threshold for c in self.frame_confs) / len(self.frame_confs)

    @property
    def events_per_hour(self) -> float | None:
        if self.video_seconds <= 0:
            return None
        return self.video_events / (self.video_seconds / _SECONDS_PER_HOUR)


def iter_video_frames(path: Path, sample_fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """(videodaki saniye, kare) ciftleri; `sample_fps` ile seyreltilir."""
    capture = cv2.VideoCapture(str(path))
    native_fps = capture.get(cv2.CAP_PROP_FPS) or sample_fps
    step = max(int(round(native_fps / sample_fps)), 1)
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if index % step == 0:
                yield index / native_fps, frame
            index += 1
    finally:
        capture.release()


def count_events(
    timed_confs: Sequence[tuple[float, float]], config: SafeSchoolConfig
) -> int:
    """Bir videonun (saniye, en yuksek guven) dizisini pipeline'in alarm
    yoneticisinden gecirir; acilacak SMOKE_FIRE olay sayisini dondurur."""
    manager = build_alert_manager(config)
    threshold = config.detectors.smoke_fire.conf
    events = 0
    for t, conf in timed_confs:
        candidates = []
        if conf >= threshold:
            candidates.append(
                EventCandidate(
                    event_type=EventType.SMOKE_FIRE,
                    severity=Severity.CRITICAL,
                    score=conf,
                    camera_id=_CAMERA_ID,
                    track_ids=(),
                    timestamp=t,
                )
            )
        events += len(manager.process(candidates, now=t))
    return events


def evaluate_category(
    directory: Path, max_conf: MaxConfFn, config: SafeSchoolConfig, sample_fps: float
) -> CategoryResult:
    result = CategoryResult(name=directory.name)
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            image = cv2.imread(str(path))
            if image is None:
                continue
            result.frame_confs.append(max_conf(image))
            result.images += 1
        elif suffix in VIDEO_SUFFIXES:
            timed = [(t, max_conf(frame)) for t, frame in iter_video_frames(path, sample_fps)]
            if not timed:
                continue
            result.frame_confs.extend(c for _, c in timed)
            result.video_seconds += timed[-1][0] + 1.0 / sample_fps
            result.video_events += count_events(timed, config)
            result.videos += 1
    return result


def format_report(results: Sequence[CategoryResult], thresholds: Sequence[float]) -> str:
    header = "| Kategori | Goruntu | Video | Kare |" + "".join(
        f" FP@{t:.2f} |" for t in thresholds
    ) + " Olay | Olay/video-saat |"
    sep = "|" + "---|" * (5 + len(thresholds) + 1)
    lines = ["# SMOKE_FIRE zor-negatif degerlendirmesi", "", header, sep]
    for r in results:
        per_hour = "-" if r.events_per_hour is None else f"{r.events_per_hour:.2f}"
        fp = "".join(f" {r.frame_fp_rate(t) * 100:.1f}% |" for t in thresholds)
        lines.append(
            f"| {r.name} | {r.images} | {r.videos} | {len(r.frame_confs)} |{fp}"
            f" {r.video_events} | {per_hour} |"
        )
    lines += [
        "",
        "Kare FP: en yuksek guveni esigi gecen negatif kare orani. Olay: config'teki",
        "zamansal dogrulama (alerts + per_type.SMOKE_FIRE) ve detectors.smoke_fire.conf ile.",
    ]
    return "\n".join(lines)


def build_yolo_max_conf(weights: str, device: str | None, imgsz: int, min_conf: float) -> MaxConfFn:
    from ultralytics import YOLO

    model = YOLO(weights)

    def max_conf(image: np.ndarray) -> float:
        result = model.predict(image, conf=min_conf, device=device, imgsz=imgsz, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return 0.0
        return float(result.boxes.conf.max())

    return max_conf


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SMOKE_FIRE zor-negatif degerlendirmesi")
    ap.add_argument("--root", required=True, help="Kategori alt klasorlerini iceren kok")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None, help="cuda | cpu (bos = otomatik)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--sample-fps", type=float, default=5.0)
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--output", default="outputs/smoke_fire_hard_negatives.md")
    args = ap.parse_args(argv)

    root = Path(args.root)
    categories = sorted(p for p in root.iterdir() if p.is_dir())
    if not categories:
        raise SystemExit(f"{root} altinda kategori klasoru yok")

    config = load_config(args.config)
    max_conf = build_yolo_max_conf(args.weights, args.device, args.imgsz, args.min_conf)
    results = [evaluate_category(c, max_conf, config, args.sample_fps) for c in categories]

    report = format_report(results, args.thresholds)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
