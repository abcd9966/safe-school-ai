"""FIGHT yolunu (kural dedektoru -> istege bagli dogrulayici -> alarm yoneticisi)
etiketli gercek videolarda video duzeyinde olcer.

Her video icin poz + takip BIR KEZ calisir; ayni track gecmisi uzerinde su
ayarlar birlikte degerlendirilir (birebir ayni veride karsilastirma):
  - "kural": yalnizca kural tabanli FightDetector
  - "kural+dog@t": kural adayi, dogrulayici olasiligi >= t ise gecer
Her ayarin kendi AlertManager'i (k-of-n dogrulama, cooldown) vardir; bir
videoda en az bir FIGHT olayi olusursa o video "alarm verdi" sayilir.

Klasor yapisi (RWF-2000): <root>/<split>/Fight/*.avi, <root>/<split>/NonFight/*.avi

Ornek:
    python scripts/evaluate_fight_videos.py --dataset-dir /kaggle/input/.../RWF-2000 \\
        --verifier-weights runs/fight_pose/best.pt --device cuda \\
        --output-csv fight_video_eval.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import EventCandidate, EventType
from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.pose_fight_classifier import (
    PoseFightVerifierProtocol,
    TorchPoseFightVerifier,
)
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import SafeSchoolConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.vision.tracker import PoseTracker

logger = logging.getLogger(__name__)

_VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".webm"}
RULE_ONLY = "kural"


@dataclass
class VideoResult:
    path: str
    label: int
    frames: int = 0
    max_people: int = 0
    rule_candidate_frames: int = 0
    max_verifier_prob: float = 0.0
    first_alarm_s: dict[str, float | None] = field(default_factory=dict)


def list_labeled_videos(root: Path, split: str) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for sub, label in (("Fight", 1), ("NonFight", 0)):
        folder = root / split / sub
        if not folder.is_dir():
            raise SystemExit(f"Klasor yok: {folder}")
        items.extend(
            (p, label)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES
        )
    return items


def setting_names(thresholds: list[float], with_verifier: bool) -> list[str]:
    names = [RULE_ONLY]
    if with_verifier:
        names += [f"kural+dog@{t:g}" for t in thresholds]
    return names


def build_fight_detector(config: SafeSchoolConfig, overrides: dict[str, float]) -> FightDetector:
    fc = config.detectors.fight
    return FightDetector(
        proximity=overrides.get("proximity", fc.proximity),
        wrist_speed=overrides.get("wrist_speed", fc.wrist_speed),
        min_duration_s=overrides.get("min_duration_s", fc.min_duration_s),
        window_s=fc.window_s,
        keypoint_conf_threshold=config.model.keypoint_conf_threshold,
        critical_duration_s=fc.critical_duration_s,
        direction_cos_threshold=fc.direction_cos_threshold,
        overlap_iou_threshold=fc.overlap_iou_threshold,
        verifier=None,  # dogrulayici asagida, ayar basina esikle uygulanir
    )


def new_alert_manager(config: SafeSchoolConfig) -> AlertManager:
    a = config.alerts
    return AlertManager(
        confirm_k=a.confirm_k,
        confirm_n=a.confirm_n,
        cooldown_s=a.cooldown_s,
        timeout_min=a.timeout_min,
    )


def evaluate_video(
    path: Path,
    label: int,
    config: SafeSchoolConfig,
    detector: FightDetector,
    verifier: PoseFightVerifierProtocol | None,
    thresholds: list[float],
    target_fps: float,
    device: Literal["auto", "cpu", "cuda"],
) -> VideoResult:
    result = VideoResult(path=str(path), label=label)
    names = setting_names(thresholds, verifier is not None)
    managers = {name: new_alert_manager(config) for name in names}
    result.first_alarm_s = {name: None for name in names}
    window_s = config.detectors.fight.window_s

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.warning("Video acilamadi: %s", path)
        return result
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(1, round(src_fps / target_fps))

    # Her video icin yeni takipci: ByteTrack durumu videolar arasinda tasinmaz.
    tracker = PoseTracker(
        weights=config.model.pose_weights, conf=config.model.conf, device=device
    )
    buffer = TrackBuffer(
        window_seconds=max(10.0, window_s * 2),
        smooth_keypoints=config.model.smooth_keypoints,
        min_cutoff=config.model.smooth_min_cutoff,
        beta=config.model.smooth_beta,
        min_confidence=config.model.keypoint_conf_threshold,
    )
    index = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if index % step == 0:
                now = index / max(src_fps, 1.0)
                observations = tracker.track(image, timestamp=now, frame_index=index)
                buffer.update(observations, now=now)
                result.frames += 1
                result.max_people = max(result.max_people, len(observations))
                tracks = buffer.active_tracks()
                rule = detector.evaluate(tracks, camera_id="eval", now=now)
                if rule:
                    result.rule_candidate_frames += 1
                per_setting = score_candidates(
                    rule, tracks, verifier, thresholds, now - window_s, result
                )
                for name in names:
                    events = managers[name].process(per_setting.get(name, []), now=now)
                    if any(e.event_type == EventType.FIGHT for e in events) and (
                        result.first_alarm_s[name] is None
                    ):
                        result.first_alarm_s[name] = now
            index += 1
    finally:
        cap.release()
    return result


def score_candidates(
    rule: list[EventCandidate],
    tracks: Any,
    verifier: PoseFightVerifierProtocol | None,
    thresholds: list[float],
    window_start: float,
    result: VideoResult,
) -> dict[str, list[EventCandidate]]:
    """Kural adaylarini her ayar icin filtreler (FightDetector'daki dogrulayici
    mantigiyla ayni: ayni pencere, olasilik >= esik ise gecer, skor = olasilik)."""
    out: dict[str, list[EventCandidate]] = {RULE_ONLY: list(rule)}
    if verifier is None:
        return out
    for t in thresholds:
        out[f"kural+dog@{t:g}"] = []
    for cand in rule:
        id_a, id_b = cand.track_ids
        obs_a = [o for o in tracks[id_a].observations if o.timestamp >= window_start]
        obs_b = [o for o in tracks[id_b].observations if o.timestamp >= window_start]
        prob = verifier.predict_fight_probability(obs_a, obs_b)
        result.max_verifier_prob = max(result.max_verifier_prob, prob)
        for t in thresholds:
            if prob >= t:
                out[f"kural+dog@{t:g}"].append(
                    EventCandidate(
                        event_type=cand.event_type,
                        severity=cand.severity,
                        score=prob,
                        camera_id=cand.camera_id,
                        track_ids=cand.track_ids,
                        timestamp=cand.timestamp,
                        details={**cand.details, "verifier_prob": prob},
                    )
                )
    return out


def summarize(results: list[VideoResult], names: list[str]) -> list[str]:
    n_pos = sum(r.label == 1 for r in results)
    n_neg = len(results) - n_pos
    lines = [
        f"Video: {len(results)} (kavga {n_pos}, normal {n_neg}); "
        f"kural adayi uretilen kavga videosu: "
        f"{sum(r.label == 1 and r.rule_candidate_frames > 0 for r in results)}/{n_pos}, "
        f"normal: {sum(r.label == 0 and r.rule_candidate_frames > 0 for r in results)}/{n_neg}",
        f"{'Ayar':<16}{'Recall':>10}{'Precision':>11}{'Yanlis alarm':>15}{'Gecikme':>10}",
    ]
    for name in names:
        tp = sum(r.label == 1 and r.first_alarm_s[name] is not None for r in results)
        fp = sum(r.label == 0 and r.first_alarm_s[name] is not None for r in results)
        recall = tp / n_pos if n_pos else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        delays = [
            r.first_alarm_s[name] for r in results
            if r.label == 1 and r.first_alarm_s[name] is not None
        ]
        delay = f"{sum(delays) / len(delays):.2f}s" if delays else "-"
        lines.append(
            f"{name:<16}{recall:>10.1%}{precision:>11.1%}{fpr:>15.1%}{delay:>10}"
            f"   (TP {tp}/{n_pos}, FP {fp}/{n_neg})"
        )
    return lines


def write_csv(path: Path, results: list[VideoResult], names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["video", "label", "frames", "max_people", "rule_candidate_frames",
             "max_verifier_prob", *[f"alarm_s[{n}]" for n in names]]
        )
        for r in results:
            writer.writerow(
                [r.path, r.label, r.frames, r.max_people, r.rule_candidate_frames,
                 f"{r.max_verifier_prob:.4f}",
                 *["" if r.first_alarm_s[n] is None else f"{r.first_alarm_s[n]:.2f}"
                   for n in names]]
            )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FIGHT yolunu etiketli videolarda olcer")
    ap.add_argument("--dataset-dir", required=True, help="RWF-2000 koku (train/ ve val/ icerir)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--verifier-weights", default=None, help="Verilmezse yalniz kural olculur")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--fps", type=float, default=15.0, help="Islenecek kare hizi")
    ap.add_argument("--limit", type=int, default=None, help="Sinif basina en fazla video")
    ap.add_argument("--proximity", type=float, default=None, help="Kural esigini ezer")
    ap.add_argument("--wrist-speed", type=float, default=None, help="Kural esigini ezer")
    ap.add_argument("--min-duration", type=float, default=None, help="Kural esigini ezer")
    ap.add_argument("--output-csv", default="outputs/fight_video_eval.csv")
    ap.add_argument("--log-level", default="INFO")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    config = load_config(args.config)

    overrides = {
        key: value
        for key, value in (
            ("proximity", args.proximity),
            ("wrist_speed", args.wrist_speed),
            ("min_duration_s", args.min_duration),
        )
        if value is not None
    }
    detector = build_fight_detector(config, overrides)
    verifier = (
        TorchPoseFightVerifier(
            args.verifier_weights,
            device=args.device,
            min_confidence=config.model.keypoint_conf_threshold,
        )
        if args.verifier_weights
        else None
    )
    thresholds = sorted(args.thresholds)
    names = setting_names(thresholds, verifier is not None)

    items = list_labeled_videos(Path(args.dataset_dir), args.split)
    if args.limit is not None:
        pos = [i for i in items if i[1] == 1][: args.limit]
        neg = [i for i in items if i[1] == 0][: args.limit]
        items = pos + neg
    logger.info(
        "%d video, ayarlar: %s, kural esikleri: %s", len(items), names, overrides or "config"
    )

    results: list[VideoResult] = []
    started = time.time()
    for i, (path, label) in enumerate(items, 1):
        results.append(
            evaluate_video(
                path, label, config, detector, verifier, thresholds, args.fps, args.device
            )
        )
        if i % 50 == 0 or i == len(items):
            logger.info("%d/%d video (%.0f sn)", i, len(items), time.time() - started)

    write_csv(Path(args.output_csv), results, names)
    for line in summarize(results, names):
        print(line)
    print(f"Video basina sonuc: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
