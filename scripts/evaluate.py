"""Etiketli videolara karsi dedektor performansini olcer.

Etiket formati (data/labels/*.csv):
`video,event_type,start_s,end_s,distance,lighting,hard_negative_type`
(`start_s`/`end_s`, videonun basindan saniye olarak gercek olay araligi).
Son uc sutun istege baglidir ve yalnizca WEAPON icin kullanilir
(CLAUDE.md Bolum 2.1: "degerlendirme raporu ... farkli isik kosullarinda,
mesafelerde ... performansi ayri ayri gosterir"). `hard_negative_type`
doluysa (ornek: "telefon", "semsiye") o satir gercek bir silah degil,
yanlis alarm testi icin bir zor negatif penceresidir.

Videolari pipeline'dan (`safeschool.pipeline.Pipeline`) gecirip olay
bazinda zaman-orleambasi eslesmesi yapar; precision, recall, kamera-saat
basina yanlis alarm, ortalama/maks gecikme ve FPS hesaplar. Sonucu
CLAUDE.md Bolum 9 hedef tablosuyla karsilastirmali bir markdown rapor
olarak yazar.

`--sweep-param`/`--sweep-values` ile config'teki bir esigi tarayip
metriklerin nasil degistigini gosteren basit bir tablo uretir.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from safeschool.config import SafeSchoolConfig, SourceConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import Pipeline

logger = logging.getLogger(__name__)

# CLAUDE.md Bolum 9 + Bolum 2.1 (WEAPON)
_TARGETS: dict[str, tuple[str, float]] = {
    "FALL_recall": ("FALL recall", 0.85),
    "FALL_precision": ("FALL precision", 0.80),
    "FIGHT_recall": ("FIGHT recall", 0.75),
    "FIGHT_precision": ("FIGHT precision", 0.70),
    "INTRUSION_recall": ("INTRUSION recall", 0.95),
    "WEAPON_recall": ("WEAPON recall", 0.85),
    "WEAPON_precision": ("WEAPON precision", 0.90),
}
_FALSE_ALARM_TARGET_PER_CAMERA_HOUR = 1.0
_DELAY_TARGET_S = 5.0
_FPS_TARGET = 10.0
_SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class LabeledEvent:
    video: str
    event_type: str
    start_s: float
    end_s: float
    # Sadece WEAPON icin: CLAUDE.md Bolum 2.1 degerlendirme kirilimi.
    distance: str | None = None
    lighting: str | None = None
    hard_negative_type: str | None = None


@dataclass(frozen=True)
class DetectedEvent:
    video: str
    event_type: str
    severity: str
    relative_time_s: float


@dataclass(frozen=True)
class MatchResult:
    true_positives: tuple[tuple[LabeledEvent, DetectedEvent], ...]
    false_negatives: tuple[LabeledEvent, ...]
    false_positives: tuple[DetectedEvent, ...]


@dataclass(frozen=True)
class Metrics:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    avg_delay_s: float | None
    max_delay_s: float | None


def load_labels(path: Path) -> list[LabeledEvent]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return [
            LabeledEvent(
                video=row["video"],
                event_type=row["event_type"],
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
                distance=row.get("distance") or None,
                lighting=row.get("lighting") or None,
                hard_negative_type=row.get("hard_negative_type") or None,
            )
            for row in csv.DictReader(f)
        ]


def split_weapon_labels(
    labels: list[LabeledEvent],
) -> tuple[list[LabeledEvent], list[LabeledEvent]]:
    """WEAPON etiketlerini gercek pozitif (silah var) ve zor negatif
    (`hard_negative_type` dolu) olarak ikiye ayirir. Diger turler etkilenmez."""
    true_labels: list[LabeledEvent] = []
    hard_negatives: list[LabeledEvent] = []
    for label in labels:
        if label.event_type == "WEAPON" and label.hard_negative_type:
            hard_negatives.append(label)
        else:
            true_labels.append(label)
    return true_labels, hard_negatives


def load_labels_from_dir_or_file(path: Path) -> list[LabeledEvent]:
    csv_files = [path] if path.is_file() else sorted(path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Etiket dosyasi bulunamadi: {path}")
    labels: list[LabeledEvent] = []
    for csv_file in csv_files:
        labels.extend(load_labels(csv_file))
    return labels


def match_events(
    labels: list[LabeledEvent], detections: list[DetectedEvent]
) -> MatchResult:
    """Her etiketli olay icin, ayni video+turde ve zaman penceresi icinde
    bir tespit varsa eslesir (TP); yoksa kacirilmistir (FN). Hicbir etikete
    eslenmeyen tespitler yanlis alarmdir (FP)."""
    unmatched = list(detections)
    true_positives: list[tuple[LabeledEvent, DetectedEvent]] = []
    false_negatives: list[LabeledEvent] = []

    for label in labels:
        match = next(
            (
                d
                for d in unmatched
                if d.video == label.video
                and d.event_type == label.event_type
                and label.start_s <= d.relative_time_s <= label.end_s
            ),
            None,
        )
        if match is None:
            false_negatives.append(label)
        else:
            true_positives.append((label, match))
            unmatched.remove(match)

    return MatchResult(
        true_positives=tuple(true_positives),
        false_negatives=tuple(false_negatives),
        false_positives=tuple(unmatched),
    )


def compute_metrics(match: MatchResult) -> Metrics:
    tp = len(match.true_positives)
    fp = len(match.false_positives)
    fn = len(match.false_negatives)

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None

    delays = [d.relative_time_s - label.start_s for label, d in match.true_positives]
    avg_delay = sum(delays) / len(delays) if delays else None
    max_delay = max(delays) if delays else None

    return Metrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        avg_delay_s=avg_delay,
        max_delay_s=max_delay,
    )


def metrics_by_event_type(match: MatchResult) -> dict[str, Metrics]:
    types = (
        {label.event_type for label, _ in match.true_positives}
        | {label.event_type for label in match.false_negatives}
        | {d.event_type for d in match.false_positives}
    )
    result: dict[str, Metrics] = {}
    for event_type in sorted(types):
        subset = MatchResult(
            true_positives=tuple(
                (label, d) for label, d in match.true_positives if label.event_type == event_type
            ),
            false_negatives=tuple(
                label for label in match.false_negatives if label.event_type == event_type
            ),
            false_positives=tuple(d for d in match.false_positives if d.event_type == event_type),
        )
        result[event_type] = compute_metrics(subset)
    return result


def weapon_recall_by_dimension(
    match: MatchResult, dimension: Literal["distance", "lighting"]
) -> dict[str, Metrics]:
    """WEAPON etiketleri icin, verilen boyuta (mesafe veya isik kosulu)
    gore ayri recall hesaplar (CLAUDE.md Bolum 2.1 degerlendirme kirilimi).
    Precision bu kirilimda hesaplanmaz: yanlis alarmlar belirli bir etikete
    (dolayisiyla mesafeye/isiga) bagli degildir."""

    def _bucket(label: LabeledEvent) -> str:
        return getattr(label, dimension) or "bilinmeyen"

    weapon_tp = [(label, d) for label, d in match.true_positives if label.event_type == "WEAPON"]
    weapon_fn = [label for label in match.false_negatives if label.event_type == "WEAPON"]

    keys = {_bucket(label) for label, _ in weapon_tp} | {_bucket(label) for label in weapon_fn}
    result: dict[str, Metrics] = {}
    for key in sorted(keys):
        subset = MatchResult(
            true_positives=tuple((lb, d) for lb, d in weapon_tp if _bucket(lb) == key),
            false_negatives=tuple(lb for lb in weapon_fn if _bucket(lb) == key),
            false_positives=(),
        )
        result[key] = compute_metrics(subset)
    return result


@dataclass(frozen=True)
class HardNegativeResult:
    """Bir zor negatif turu (CLAUDE.md: telefon, semsiye, sopa, matara,
    kalem kutusu, oyuncak tabanca) icin yanlis alarm sayisi."""

    hard_negative_type: str
    total: int
    false_alarms: int

    @property
    def false_alarm_rate(self) -> float | None:
        return self.false_alarms / self.total if self.total else None


def evaluate_hard_negatives(
    hard_negatives: list[LabeledEvent], detections: list[DetectedEvent]
) -> list[HardNegativeResult]:
    """Her zor negatif penceresi icin, o pencerede yanlislikla bir WEAPON
    tespiti olusup olusmadigini (yanlis alarm) kontrol eder."""
    by_type: dict[str, list[LabeledEvent]] = {}
    for label in hard_negatives:
        by_type.setdefault(label.hard_negative_type or "bilinmeyen", []).append(label)

    results: list[HardNegativeResult] = []
    for hn_type, type_labels in sorted(by_type.items()):
        false_alarms = sum(
            1
            for label in type_labels
            if any(
                d.video == label.video
                and d.event_type == "WEAPON"
                and label.start_s <= d.relative_time_s <= label.end_s
                for d in detections
            )
        )
        results.append(
            HardNegativeResult(
                hard_negative_type=hn_type, total=len(type_labels), false_alarms=false_alarms
            )
        )
    return results


# Runner: belirli bir video icin pipeline'i calistirir, tespit edilen
# olaylari + video suresini (s) + olculen FPS'i dondurur. Testlerde gercek
# model/video gerekmeden sahte bir runner enjekte edilebilir.
VideoRunner = Callable[[SafeSchoolConfig, str, str], tuple[list[DetectedEvent], float, float]]


def run_video_with_real_pipeline(
    config: SafeSchoolConfig, video_path: str, camera_id: str
) -> tuple[list[DetectedEvent], float, float]:
    base_source = next((s for s in config.sources if s.id == camera_id), config.sources[0])
    source = SourceConfig(id=base_source.id, uri=video_path, max_fps=base_source.max_fps)

    db_path = f"data/db/eval_{Path(video_path).stem}.db"
    snapshot_dir = f"outputs/eval_snapshots/{Path(video_path).stem}"
    pipeline = Pipeline.from_config(
        config=config, source=source, db_path=db_path, snapshot_dir=snapshot_dir
    )

    started_at = time.monotonic()
    new_events = pipeline.run()
    elapsed = time.monotonic() - started_at

    first_ts = pipeline.first_frame_timestamp or 0.0
    last_ts = pipeline.last_frame_timestamp or first_ts
    duration_s = max(last_ts - first_ts, 0.0)
    fps = pipeline.frames_processed / elapsed if elapsed > 0 else 0.0

    detected = [
        DetectedEvent(
            video=video_path,
            event_type=event.event_type.value,
            severity=event.severity.value,
            relative_time_s=event.started_at - first_ts,
        )
        for event in new_events
    ]
    return detected, duration_s, fps


@dataclass(frozen=True)
class EvalReport:
    overall: Metrics
    by_type: dict[str, Metrics]
    false_alarms_warning_or_above: int
    total_hours: float
    false_alarm_rate_per_camera_hour: float | None
    avg_fps: float | None
    weapon_recall_by_distance: dict[str, Metrics] = field(default_factory=dict)
    weapon_recall_by_lighting: dict[str, Metrics] = field(default_factory=dict)
    weapon_hard_negatives: list[HardNegativeResult] = field(default_factory=list)


def evaluate_labels(
    labels: list[LabeledEvent],
    config: SafeSchoolConfig,
    camera_id: str,
    runner: VideoRunner = run_video_with_real_pipeline,
) -> EvalReport:
    true_labels, hard_negatives = split_weapon_labels(labels)

    by_video: dict[str, list[LabeledEvent]] = {}
    for label in labels:
        by_video.setdefault(label.video, []).append(label)

    all_detected: list[DetectedEvent] = []
    total_duration_s = 0.0
    fps_samples: list[float] = []

    for video in by_video:
        detected, duration_s, fps = runner(config, video, camera_id)
        all_detected.extend(detected)
        total_duration_s += duration_s
        fps_samples.append(fps)

    match = match_events(true_labels, all_detected)
    overall = compute_metrics(match)
    by_type = metrics_by_event_type(match)

    false_alarms_warning_or_above = sum(
        1 for d in match.false_positives if d.severity in ("UYARI", "KRITIK")
    )
    total_hours = total_duration_s / _SECONDS_PER_HOUR
    false_alarm_rate = (
        false_alarms_warning_or_above / total_hours if total_hours > 0 else None
    )
    avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else None

    return EvalReport(
        overall=overall,
        by_type=by_type,
        false_alarms_warning_or_above=false_alarms_warning_or_above,
        total_hours=total_hours,
        false_alarm_rate_per_camera_hour=false_alarm_rate,
        avg_fps=avg_fps,
        weapon_recall_by_distance=weapon_recall_by_dimension(match, "distance"),
        weapon_recall_by_lighting=weapon_recall_by_dimension(match, "lighting"),
        weapon_hard_negatives=evaluate_hard_negatives(hard_negatives, all_detected),
    )


def _fmt_pct(value: float | None) -> str:
    return f"%{value * 100:.1f}" if value is not None else "-"


def _fmt_s(value: float | None) -> str:
    return f"{value:.2f} sn" if value is not None else "-"


def _fmt_rate(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def _status(value: float | None, target: float, higher_is_better: bool) -> str:
    if value is None:
        return "-"
    ok = value >= target if higher_is_better else value <= target
    if ok:
        return "OK"
    return "HEDEFIN ALTINDA" if higher_is_better else "HEDEFIN USTUNDE"


def render_report(report: EvalReport) -> str:
    lines = ["# SAFE SCHOOL AI - Degerlendirme Raporu", ""]
    lines.append(f"Toplam islenen video suresi: {report.total_hours:.2f} saat.")
    lines.append("")

    lines.append("## CLAUDE.md Bolum 9 hedef tablosuyla karsilastirma")
    lines.append("")
    lines.append("| Metrik | Hedef | Olculen | Durum |")
    lines.append("|---|---|---|---|")
    for key, (label, target) in _TARGETS.items():
        event_type, metric_name = key.rsplit("_", 1)
        metrics = report.by_type.get(event_type)
        measured = getattr(metrics, metric_name) if metrics is not None else None
        status = _status(measured, target, higher_is_better=True)
        lines.append(f"| {label} | >= {_fmt_pct(target)} | {_fmt_pct(measured)} | {status} |")

    fa_rate = report.false_alarm_rate_per_camera_hour
    fa_status = _status(fa_rate, _FALSE_ALARM_TARGET_PER_CAMERA_HOUR, higher_is_better=False)
    lines.append(
        f"| Yanlis alarm (UYARI ve ustu) "
        f"| <= {_FALSE_ALARM_TARGET_PER_CAMERA_HOUR:.2f}/kamera-saat "
        f"| {_fmt_rate(fa_rate)}/kamera-saat | {fa_status} |"
    )

    max_delay = report.overall.max_delay_s
    delay_status = _status(max_delay, _DELAY_TARGET_S, higher_is_better=False)
    lines.append(
        f"| Tespitten uyariya gecikme (maks) | <= {_DELAY_TARGET_S:.0f} sn "
        f"| {_fmt_s(max_delay)} | {delay_status} |"
    )

    fps_status = _status(report.avg_fps, _FPS_TARGET, higher_is_better=True)
    lines.append(
        f"| Islem hizi (FPS) | >= {_FPS_TARGET:.0f} | {_fmt_rate(report.avg_fps)} | {fps_status} |"
    )
    lines.append("")

    lines.append("## Ture gore ayrintili sonuclar")
    lines.append("")
    lines.append("| Tur | TP | FP | FN | Precision | Recall | Ort. gecikme |")
    lines.append("|---|---|---|---|---|---|---|")
    for event_type, m in sorted(report.by_type.items()):
        lines.append(
            f"| {event_type} | {m.true_positives} | {m.false_positives} | {m.false_negatives} "
            f"| {_fmt_pct(m.precision)} | {_fmt_pct(m.recall)} | {_fmt_s(m.avg_delay_s)} |"
        )
    lines.append("")

    lines.append("## Genel (tum turler birlesik)")
    lines.append("")
    o = report.overall
    lines.append(
        f"TP={o.true_positives}, FP={o.false_positives}, FN={o.false_negatives}, "
        f"Precision={_fmt_pct(o.precision)}, Recall={_fmt_pct(o.recall)}, "
        f"Ort. gecikme={_fmt_s(o.avg_delay_s)}, Maks gecikme={_fmt_s(o.max_delay_s)}"
    )
    lines.append("")

    has_weapon_breakdown = (
        report.weapon_recall_by_distance
        or report.weapon_recall_by_lighting
        or report.weapon_hard_negatives
    )
    if has_weapon_breakdown:
        lines.extend(_render_weapon_breakdown(report))

    return "\n".join(lines)


def _render_weapon_breakdown(report: EvalReport) -> list[str]:
    """CLAUDE.md Bolum 2.1: "degerlendirme raporu, farkli isik kosullarinda,
    mesafelerde ve kamera acilarinda performansi ayri ayri gosterir"."""
    lines = ["## Silah tespiti kirilimi (CLAUDE.md Bolum 2.1)", ""]

    def _recall_row(key: str, m: Metrics) -> str:
        return f"| {key} | {m.true_positives} | {m.false_negatives} | {_fmt_pct(m.recall)} |"

    if report.weapon_recall_by_distance:
        lines.append("### Mesafeye gore recall")
        lines.append("")
        lines.append("| Mesafe | TP | FN | Recall |")
        lines.append("|---|---|---|---|")
        for key, m in sorted(report.weapon_recall_by_distance.items()):
            lines.append(_recall_row(key, m))
        lines.append("")

    if report.weapon_recall_by_lighting:
        lines.append("### Isik kosuluna gore recall")
        lines.append("")
        lines.append("| Isik | TP | FN | Recall |")
        lines.append("|---|---|---|---|")
        for key, m in sorted(report.weapon_recall_by_lighting.items()):
            lines.append(_recall_row(key, m))
        lines.append("")

    if report.weapon_hard_negatives:
        lines.append("### Zor negatif turune gore yanlis alarm")
        lines.append("")
        lines.append("| Zor negatif turu | Toplam | Yanlis alarm | Oran |")
        lines.append("|---|---|---|---|")
        for hn in report.weapon_hard_negatives:
            lines.append(
                f"| {hn.hard_negative_type} | {hn.total} | {hn.false_alarms} "
                f"| {_fmt_pct(hn.false_alarm_rate)} |"
            )
        lines.append("")

    return lines


def _get_dotted(config: SafeSchoolConfig, dotted_path: str) -> object:
    obj: object = config
    for part in dotted_path.split("."):
        obj = getattr(obj, part)
    return obj


def _set_dotted(config: SafeSchoolConfig, dotted_path: str, value: float) -> None:
    parts = dotted_path.split(".")
    obj: object = config
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def run_sweep(
    labels: list[LabeledEvent],
    config: SafeSchoolConfig,
    camera_id: str,
    dotted_path: str,
    values: list[float],
    runner: VideoRunner = run_video_with_real_pipeline,
) -> str:
    lines = [
        "# SAFE SCHOOL AI - Esik Taramasi",
        "",
        f"Parametre: `{dotted_path}`",
        "",
        "| Deger | TP | FP | FN | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for value in values:
        config_copy = config.model_copy(deep=True)
        _set_dotted(config_copy, dotted_path, value)
        report = evaluate_labels(labels, config_copy, camera_id, runner=runner)
        m = report.overall
        lines.append(
            f"| {value} | {m.true_positives} | {m.false_positives} | {m.false_negatives} "
            f"| {_fmt_pct(m.precision)} | {_fmt_pct(m.recall)} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Etiketli videolara karsi dedektor performansini olcer."
    )
    parser.add_argument("--labels", default="data/labels", help="CSV dosyasi veya klasor")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--camera", default=None, help="config'teki hangi kaynak kullanilsin")
    parser.add_argument("--output", default="outputs/eval_report.md")
    parser.add_argument("--sweep-param", default=None, help="ornek: detectors.fall.hip_drop_speed")
    parser.add_argument("--sweep-values", default=None, help="virgulle ayrilmis sayilar")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    config = load_config(args.config)
    if not config.sources:
        raise SystemExit(f"{args.config} icinde hic kaynak tanimli degil")
    camera_id = args.camera or config.sources[0].id

    labels = load_labels_from_dir_or_file(Path(args.labels))
    if not labels:
        raise SystemExit(f"{args.labels} icinde etiket satiri bulunamadi")

    if args.sweep_param and args.sweep_values:
        values = [float(v) for v in args.sweep_values.split(",")]
        report_text = run_sweep(labels, config, camera_id, args.sweep_param, values)
    else:
        report = evaluate_labels(labels, config, camera_id)
        report_text = render_report(report)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Rapor yazildi: %s", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
