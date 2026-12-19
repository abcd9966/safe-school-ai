"""FIGHT yolunu (kural dedektoru -> istege bagli dogrulayici -> alarm yoneticisi)
etiketli gercek videolarda video duzeyinde olcer.

Her video icin poz + takip BIR KEZ calisir; ayni track gecmisi uzerinde su
ayarlar birlikte degerlendirilir (birebir ayni veride karsilastirma):
  - "kural": yalnizca kural tabanli FightDetector
  - "kural+dog@t": kural adayi, dogrulayici olasiligi >= t ise gecer
Her ayarin kendi AlertManager'i (k-of-n dogrulama, cooldown) vardir; bir
videoda en az bir FIGHT olayi olusursa o video "alarm verdi" sayilir.

Kural esik taramasi: `--rule-grid 0.8,2.5,1.5 1.5,1.0,0.5` her
"yakinlik,bilek_hizi,min_sure" ucluleri icin ayri dedektor kurar; isimler
"kural[0.8/2.5/1.5]" ve "kural[...]+dog@t" olur. Poz/takip yine bir kez
calisir. `--save-tracks f.pkl` takip sonuclarini kaydeder, `--load-tracks
f.pkl` videoyu hic acmadan ayni sonuclar uzerinde yeniden olcer (yerelde
hizli esik ayari icin).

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
import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2

from safeschool.alerts.manager import AlertManager
from safeschool.alerts.models import EventCandidate, EventType
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.detectors.fight import FightDetector
from safeschool.analysis.detectors.fight_volume import VolumeFightDetector
from safeschool.analysis.fight_volume import VolumeFightClassifier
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


def setting_names(
    thresholds: list[float], with_verifier: bool, prefix: str = RULE_ONLY
) -> list[str]:
    names = [prefix]
    if with_verifier:
        names += [f"{prefix}+dog@{t:g}" for t in thresholds]
    return names


def rule_prefix(rule: tuple[float, float, float] | None) -> str:
    if rule is None:
        return RULE_ONLY
    return f"{RULE_ONLY}[{rule[0]:g}/{rule[1]:g}/{rule[2]:g}]"


def parse_rule(text: str) -> tuple[float, float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("kural uclusu 'yakinlik,bilek_hizi,min_sure' olmali")
    return parts[0], parts[1], parts[2]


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


Frames = list[tuple[float, list[Any]]]


def track_video(
    path: Path,
    config: SafeSchoolConfig,
    target_fps: float,
    device: Literal["auto", "cpu", "cuda"],
) -> Frames:
    """Videoyu target_fps'e orneklayip her karenin (zaman, gozlemler) listesini dondurur."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.warning("Video acilamadi: %s", path)
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(1, round(src_fps / target_fps))
    # Her video icin yeni takipci: ByteTrack durumu videolar arasinda tasinmaz.
    tracker = PoseTracker(
        weights=config.model.pose_weights, conf=config.model.conf, device=device
    )
    frames: Frames = []
    index = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if index % step == 0:
                now = index / max(src_fps, 1.0)
                frames.append((now, tracker.track(image, timestamp=now, frame_index=index)))
            index += 1
    finally:
        cap.release()
    return frames


def replay_video(
    path: str,
    label: int,
    frames: Frames,
    config: SafeSchoolConfig,
    detectors: dict[str, FightDetector],
    verifier: PoseFightVerifierProtocol | None,
    thresholds: list[float],
    volume_factories: dict[str, Callable[[], BaseDetector]] | None = None,
) -> VideoResult:
    """Kayitli takip sonuclarini her kural ayari icin dedektor + alarm
    yoneticisinden gecirir. `detectors` anahtari ayar on ekidir."""
    result = VideoResult(path=path, label=label)
    window_s = config.detectors.fight.window_s
    names = {
        prefix: setting_names(thresholds, verifier is not None, prefix) for prefix in detectors
    }
    volume = {name: make() for name, make in (volume_factories or {}).items()}
    managers = {n: new_alert_manager(config) for ns in names.values() for n in ns}
    managers.update({name: new_alert_manager(config) for name in volume})
    result.first_alarm_s = dict.fromkeys(managers)
    buffer = TrackBuffer(
        window_seconds=max(10.0, window_s * 2),
        smooth_keypoints=config.model.smooth_keypoints,
        min_cutoff=config.model.smooth_min_cutoff,
        beta=config.model.smooth_beta,
        min_confidence=config.model.keypoint_conf_threshold,
    )
    for now, observations in frames:
        buffer.update(observations, now=now)
        result.frames += 1
        result.max_people = max(result.max_people, len(observations))
        tracks = buffer.active_tracks()
        for prefix, detector in detectors.items():
            rule = detector.evaluate(tracks, camera_id="eval", now=now)
            if rule and prefix == next(iter(detectors)):
                result.rule_candidate_frames += 1
            per_setting = score_candidates(
                rule, tracks, verifier, thresholds, now - window_s, result, prefix
            )
            for name in names[prefix]:
                events = managers[name].process(per_setting.get(name, []), now=now)
                if any(e.event_type == EventType.FIGHT for e in events) and (
                    result.first_alarm_s[name] is None
                ):
                    result.first_alarm_s[name] = now
        for name, det in volume.items():
            events = managers[name].process(det.evaluate(tracks, "eval", now), now=now)
            if any(e.event_type == EventType.FIGHT for e in events) and (
                result.first_alarm_s[name] is None
            ):
                result.first_alarm_s[name] = now
    return result


def score_candidates(
    rule: list[EventCandidate],
    tracks: Any,
    verifier: PoseFightVerifierProtocol | None,
    thresholds: list[float],
    window_start: float,
    result: VideoResult,
    prefix: str = RULE_ONLY,
) -> dict[str, list[EventCandidate]]:
    """Kural adaylarini her ayar icin filtreler (FightDetector'daki dogrulayici
    mantigiyla ayni: ayni pencere, olasilik >= esik ise gecer, skor = olasilik)."""
    out: dict[str, list[EventCandidate]] = {prefix: list(rule)}
    if verifier is None:
        return out
    for t in thresholds:
        out[f"{prefix}+dog@{t:g}"] = []
    for cand in rule:
        id_a, id_b = cand.track_ids
        obs_a = [o for o in tracks[id_a].observations if o.timestamp >= window_start]
        obs_b = [o for o in tracks[id_b].observations if o.timestamp >= window_start]
        prob = verifier.predict_fight_probability(obs_a, obs_b)
        result.max_verifier_prob = max(result.max_verifier_prob, prob)
        for t in thresholds:
            if prob >= t:
                out[f"{prefix}+dog@{t:g}"].append(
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
        f"{'Ayar':<30}{'Recall':>10}{'Precision':>11}{'Yanlis alarm':>15}{'Gecikme':>10}",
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
            f"{name:<30}{recall:>10.1%}{precision:>11.1%}{fpr:>15.1%}{delay:>10}"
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
    ap.add_argument("--dataset-dir", default=None, help="RWF-2000 koku (train/ ve val/ icerir)")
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
    ap.add_argument(
        "--rule-grid", type=parse_rule, nargs="+", default=None,
        help="Birden fazla 'yakinlik,bilek_hizi,min_sure' kural ayari (tek kosuda)",
    )
    ap.add_argument("--volume-weights", default=None, help="Iskelet hacmi modeli (.pt)")
    ap.add_argument(
        "--volume-thresholds", type=float, nargs="+", default=None,
        help="Hacim modeli esikleri (verilmezse checkpoint'teki dev esigi)",
    )
    ap.add_argument("--save-tracks", default=None, help="Takip sonuclarini pickle'a yaz")
    ap.add_argument("--load-tracks", default=None, help="Video yerine kayitli takipten olc")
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
    if args.rule_grid:
        detectors = {
            rule_prefix(r): build_fight_detector(
                config, {"proximity": r[0], "wrist_speed": r[1], "min_duration_s": r[2]}
            )
            for r in args.rule_grid
        }
    else:
        detectors = {RULE_ONLY: build_fight_detector(config, overrides)}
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
    names = [
        n for prefix in detectors for n in setting_names(thresholds, verifier is not None, prefix)
    ]
    volume_factories: dict[str, Callable[[], BaseDetector]] = {}
    if args.volume_weights:
        clf = VolumeFightClassifier(args.volume_weights, device=args.device)
        fc = config.detectors.fight
        for thr in args.volume_thresholds or [clf.default_threshold]:
            volume_factories[f"hacim@{thr:g}"] = (
                lambda thr=thr: VolumeFightDetector(
                    classifier=clf, threshold=thr,
                    eval_interval_s=fc.volume_eval_interval_s,
                    confirm_k=fc.volume_confirm_k, confirm_n=fc.volume_confirm_n,
                    critical_duration_s=fc.critical_duration_s,
                )
            )
        names += list(volume_factories)

    if not args.load_tracks and not args.dataset_dir:
        raise SystemExit("--dataset-dir veya --load-tracks gereklidir")
    if args.load_tracks:
        with open(args.load_tracks, "rb") as fh:
            tracked: list[tuple[str, int, Frames]] = pickle.load(fh)  # noqa: S301 - kendi dosyamiz
        logger.info("%d video kayitli takipten yuklendi", len(tracked))
    else:
        items = list_labeled_videos(Path(args.dataset_dir), args.split)
        if args.limit is not None:
            pos = [i for i in items if i[1] == 1][: args.limit]
            neg = [i for i in items if i[1] == 0][: args.limit]
            items = pos + neg
        logger.info("%d video, ayarlar: %s", len(items), names)
        tracked = []
        started = time.time()
        for i, (path, label) in enumerate(items, 1):
            tracked.append((str(path), label, track_video(path, config, args.fps, args.device)))
            if i % 50 == 0 or i == len(items):
                logger.info("%d/%d video (%.0f sn)", i, len(items), time.time() - started)
        if args.save_tracks:
            Path(args.save_tracks).parent.mkdir(parents=True, exist_ok=True)
            with open(args.save_tracks, "wb") as fh:
                pickle.dump(tracked, fh)
            logger.info("Takip sonuclari kaydedildi: %s", args.save_tracks)

    results = [
        replay_video(
            path, label, frames, config, detectors, verifier, thresholds, volume_factories
        )
        for path, label, frames in tracked
    ]

    write_csv(Path(args.output_csv), results, names)
    for line in summarize(results, names):
        print(line)
    print(f"Video basina sonuc: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
