from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safeschool.alerts.manager import AlertManager
from safeschool.analysis.detectors.fall import FallDetector
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import load_config
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import Pipeline
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository
from scripts.evaluate import (
    DetectedEvent,
    EvalReport,
    HardNegativeResult,
    LabeledEvent,
    Metrics,
    compute_metrics,
    evaluate_hard_negatives,
    evaluate_labels,
    load_labels,
    match_events,
    metrics_by_event_type,
    render_report,
    run_sweep,
    split_weapon_labels,
    weapon_recall_by_dimension,
)
from scripts.make_synthetic import fall_then_immobile_sequence


def test_load_labels_parses_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "video,event_type,start_s,end_s\n"
        "ornek.mp4,FALL,10.0,15.0\n"
        "ornek.mp4,FIGHT,20.0,25.0\n",
        encoding="utf-8",
    )
    labels = load_labels(csv_path)
    assert labels == [
        LabeledEvent(video="ornek.mp4", event_type="FALL", start_s=10.0, end_s=15.0),
        LabeledEvent(video="ornek.mp4", event_type="FIGHT", start_s=20.0, end_s=25.0),
    ]


def test_match_events_true_positive_within_window() -> None:
    labels = [LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)]
    detections = [DetectedEvent("v1.mp4", "FALL", "UYARI", 12.0)]

    match = match_events(labels, detections)
    assert len(match.true_positives) == 1
    assert match.false_negatives == ()
    assert match.false_positives == ()


def test_match_events_false_negative_when_missed() -> None:
    labels = [LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)]
    match = match_events(labels, [])
    assert match.false_negatives == (labels[0],)
    assert match.true_positives == ()


def test_match_events_false_positive_when_unmatched_detection() -> None:
    detections = [DetectedEvent("v1.mp4", "FIGHT", "UYARI", 5.0)]
    match = match_events([], detections)
    assert match.false_positives == (detections[0],)


def test_match_events_ignores_detection_from_different_video() -> None:
    labels = [LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)]
    detections = [DetectedEvent("v2.mp4", "FALL", "UYARI", 12.0)]
    match = match_events(labels, detections)
    assert match.false_negatives == (labels[0],)
    assert match.false_positives == (detections[0],)


def test_match_events_ignores_detection_outside_window() -> None:
    labels = [LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)]
    detections = [DetectedEvent("v1.mp4", "FALL", "UYARI", 30.0)]
    match = match_events(labels, detections)
    assert match.false_negatives == (labels[0],)
    assert match.false_positives == (detections[0],)


def test_compute_metrics_basic_counts_and_delay() -> None:
    label = LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)
    detection = DetectedEvent("v1.mp4", "FALL", "UYARI", 12.0)
    match = match_events([label], [detection])

    metrics = compute_metrics(match)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.avg_delay_s == pytest.approx(2.0)
    assert metrics.max_delay_s == pytest.approx(2.0)


def test_compute_metrics_none_when_no_data() -> None:
    match = match_events([], [])
    metrics = compute_metrics(match)
    assert metrics.precision is None
    assert metrics.recall is None
    assert metrics.avg_delay_s is None
    assert metrics.max_delay_s is None


def test_metrics_by_event_type_groups_correctly() -> None:
    labels = [
        LabeledEvent("v1.mp4", "FALL", 10.0, 15.0),
        LabeledEvent("v1.mp4", "FIGHT", 20.0, 25.0),
    ]
    detections = [
        DetectedEvent("v1.mp4", "FALL", "UYARI", 12.0),
        DetectedEvent("v1.mp4", "FIGHT", "UYARI", 40.0),  # FIGHT icin zaman disi -> FN + FP
    ]
    match = match_events(labels, detections)
    by_type = metrics_by_event_type(match)

    assert by_type["FALL"].true_positives == 1
    assert by_type["FIGHT"].false_negatives == 1
    assert by_type["FIGHT"].false_positives == 1


def _metrics(
    tp: int = 0,
    fp: int = 0,
    fn: int = 0,
    precision: float | None = None,
    recall: float | None = None,
    avg_delay: float | None = None,
    max_delay: float | None = None,
) -> Metrics:
    return Metrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        avg_delay_s=avg_delay,
        max_delay_s=max_delay,
    )


def test_render_report_marks_targets_met_and_missed() -> None:
    overall = _metrics(tp=10, fp=1, fn=1, precision=0.91, recall=0.91, avg_delay=1.0, max_delay=2.0)
    report = EvalReport(
        overall=overall,
        by_type={
            "FALL": _metrics(tp=9, fp=1, fn=1, precision=0.9, recall=0.9),
            "FIGHT": _metrics(tp=2, fp=0, fn=3, precision=1.0, recall=0.4),
        },
        false_alarms_warning_or_above=1,
        total_hours=2.0,
        false_alarm_rate_per_camera_hour=0.5,
        avg_fps=12.0,
    )
    text = render_report(report)

    assert "FALL recall" in text
    assert "%90.0" in text
    assert "FIGHT recall" in text
    assert "HEDEFIN ALTINDA" in text  # FIGHT recall %40 < hedef %75
    assert "OK" in text  # FALL recall (%90>=85) gibi en az bir metrik hedefi gecmeli


def test_evaluate_labels_aggregates_across_videos() -> None:
    labels = [
        LabeledEvent("v1.mp4", "FALL", 10.0, 15.0),
        LabeledEvent("v2.mp4", "FIGHT", 5.0, 8.0),
    ]

    def fake_runner(config, video_path, camera_id):
        if video_path == "v1.mp4":
            return [DetectedEvent("v1.mp4", "FALL", "UYARI", 12.0)], 3600.0, 15.0
        return [DetectedEvent("v2.mp4", "FIGHT", "UYARI", 6.0)], 1800.0, 10.0

    config = load_config("configs/default.yaml")
    report = evaluate_labels(labels, config, camera_id="bahce_1", runner=fake_runner)

    assert report.overall.true_positives == 2
    assert report.overall.false_positives == 0
    assert report.total_hours == pytest.approx(1.5)
    assert report.avg_fps == pytest.approx(12.5)
    assert report.false_alarm_rate_per_camera_hour == 0.0


def test_run_sweep_applies_each_value_to_config() -> None:
    labels = [LabeledEvent("v1.mp4", "FALL", 10.0, 15.0)]
    seen_values: list[float] = []

    def fake_runner(config, video_path, camera_id):
        seen_values.append(config.detectors.fall.hip_drop_speed)
        return [], 60.0, 10.0

    config = load_config("configs/default.yaml")
    report_text = run_sweep(
        labels,
        config,
        "bahce_1",
        "detectors.fall.hip_drop_speed",
        [0.8, 1.2, 2.0],
        runner=fake_runner,
    )

    assert seen_values == [0.8, 1.2, 2.0]
    assert "detectors.fall.hip_drop_speed" in report_text
    assert "0.8" in report_text


class _FakeVideoSource:
    def __init__(self, frames: list[Frame]) -> None:
        self._frames = iter(frames)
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


class _FakeTracker:
    def __init__(self, by_frame_index: dict) -> None:
        self._by_frame_index = by_frame_index

    def track(self, image, timestamp, frame_index):
        return self._by_frame_index.get(frame_index, [])


def test_end_to_end_matching_with_real_pipeline_and_fake_io(tmp_path: Path) -> None:
    """Gercek Pipeline + gercek dedektor/alarm yoneticisi, sadece video/model
    sahte. Tespit edilen FALL olayi, etiketli pencereyle gercekten eslesmeli."""
    observations = fall_then_immobile_sequence(
        fps=15.0, pre_fall_s=0.5, fall_duration_s=0.3, immobile_s=12.0
    )
    frames = [
        Frame(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            timestamp=obs.timestamp,
            index=obs.frame_index,
        )
        for obs in observations
    ]
    by_frame_index = {obs.frame_index: [obs] for obs in observations}

    pipeline = Pipeline(
        video_source=_FakeVideoSource(frames),
        tracker=_FakeTracker(by_frame_index),
        track_buffer=TrackBuffer(window_seconds=30.0),
        detectors=[
            FallDetector(
                torso_angle_deg=60.0,
                aspect_ratio=1.0,
                hip_drop_speed=1.2,
                immobile_seconds=10.0,
                keypoint_conf_threshold=0.3,
            )
        ],
        alert_manager=AlertManager(confirm_k=3, confirm_n=5, cooldown_s=30.0, timeout_min=15.0),
        repository=Repository(create_session_factory(str(tmp_path / "t.db"))),
        camera_id="bahce_1",
        snapshot_dir=tmp_path / "snaps",
    )

    new_events = pipeline.run()
    first_ts = pipeline.first_frame_timestamp
    assert first_ts is not None

    detected = [
        DetectedEvent(
            video="v1.mp4",
            event_type=event.event_type.value,
            severity=event.severity.value,
            relative_time_s=event.started_at - first_ts,
        )
        for event in new_events
    ]

    fall_time = next(d.relative_time_s for d in detected if d.event_type == "FALL")
    labels = [LabeledEvent("v1.mp4", "FALL", fall_time - 1.0, fall_time + 1.0)]

    match = match_events(labels, detected)
    assert len(match.true_positives) == 1


def test_load_labels_parses_optional_weapon_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "weapon_labels.csv"
    csv_path.write_text(
        "video,event_type,start_s,end_s,distance,lighting,hard_negative_type\n"
        "v1.mp4,WEAPON,5.0,8.0,yakin,gunduz,\n"
        "v1.mp4,WEAPON,20.0,22.0,,,\n"
        "v1.mp4,WEAPON,30.0,33.0,,,telefon\n",
        encoding="utf-8",
    )
    labels = load_labels(csv_path)

    assert labels[0].distance == "yakin"
    assert labels[0].lighting == "gunduz"
    assert labels[0].hard_negative_type is None
    assert labels[1].distance is None
    assert labels[2].hard_negative_type == "telefon"


def test_load_labels_without_weapon_columns_defaults_to_none(tmp_path: Path) -> None:
    csv_path = tmp_path / "plain_labels.csv"
    csv_path.write_text("video,event_type,start_s,end_s\nv1.mp4,FALL,1.0,2.0\n", encoding="utf-8")

    labels = load_labels(csv_path)
    assert labels[0].distance is None
    assert labels[0].hard_negative_type is None


def test_split_weapon_labels_separates_hard_negatives() -> None:
    true_weapon = LabeledEvent("v1.mp4", "WEAPON", 5.0, 8.0, distance="yakin")
    hard_negative = LabeledEvent("v1.mp4", "WEAPON", 20.0, 22.0, hard_negative_type="telefon")
    fall = LabeledEvent("v1.mp4", "FALL", 1.0, 2.0)

    true_labels, hard_negatives = split_weapon_labels([true_weapon, hard_negative, fall])

    assert true_labels == [true_weapon, fall]
    assert hard_negatives == [hard_negative]


def test_weapon_recall_by_dimension_groups_by_distance() -> None:
    near_label = LabeledEvent("v1.mp4", "WEAPON", 5.0, 8.0, distance="yakin")
    far_label = LabeledEvent("v1.mp4", "WEAPON", 20.0, 23.0, distance="uzak")
    near_detection = DetectedEvent("v1.mp4", "WEAPON", "KRITIK", 6.0)
    # uzak etiket icin hic tespit yok -> FN

    match = match_events([near_label, far_label], [near_detection])
    by_distance = weapon_recall_by_dimension(match, "distance")

    assert by_distance["yakin"].true_positives == 1
    assert by_distance["yakin"].recall == 1.0
    assert by_distance["uzak"].false_negatives == 1
    assert by_distance["uzak"].recall == 0.0


def test_weapon_recall_by_dimension_ignores_non_weapon_labels() -> None:
    fall_label = LabeledEvent("v1.mp4", "FALL", 1.0, 2.0, distance="yakin")
    match = match_events([fall_label], [])
    by_distance = weapon_recall_by_dimension(match, "distance")
    assert by_distance == {}


def test_evaluate_hard_negatives_counts_false_alarms_per_type() -> None:
    phone_triggered = LabeledEvent(
        "v1.mp4", "WEAPON", 10.0, 12.0, hard_negative_type="telefon"
    )
    phone_clean = LabeledEvent("v1.mp4", "WEAPON", 30.0, 32.0, hard_negative_type="telefon")
    umbrella_clean = LabeledEvent("v2.mp4", "WEAPON", 5.0, 7.0, hard_negative_type="semsiye")

    detections = [DetectedEvent("v1.mp4", "WEAPON", "KRITIK", 11.0)]  # phone_triggered'a denk gelir

    results = evaluate_hard_negatives(
        [phone_triggered, phone_clean, umbrella_clean], detections
    )
    by_type = {r.hard_negative_type: r for r in results}

    assert by_type["telefon"].total == 2
    assert by_type["telefon"].false_alarms == 1
    assert by_type["telefon"].false_alarm_rate == pytest.approx(0.5)
    assert by_type["semsiye"].total == 1
    assert by_type["semsiye"].false_alarms == 0
    assert by_type["semsiye"].false_alarm_rate == 0.0


def test_evaluate_labels_populates_weapon_breakdown() -> None:
    labels = [
        LabeledEvent("v1.mp4", "WEAPON", 5.0, 8.0, distance="yakin", lighting="gunduz"),
        LabeledEvent("v1.mp4", "WEAPON", 30.0, 32.0, hard_negative_type="telefon"),
    ]

    def fake_runner(config, video_path, camera_id):
        return (
            [DetectedEvent("v1.mp4", "WEAPON", "KRITIK", 6.0)],
            3600.0,
            12.0,
        )

    config = load_config("configs/default.yaml")
    report = evaluate_labels(labels, config, camera_id="bahce_1", runner=fake_runner)

    assert report.weapon_recall_by_distance["yakin"].recall == 1.0
    assert report.weapon_recall_by_lighting["gunduz"].recall == 1.0
    assert len(report.weapon_hard_negatives) == 1
    assert report.weapon_hard_negatives[0].hard_negative_type == "telefon"
    # Zor negatif penceresinde (30-32s) tespit yok -> yanlis alarm tetiklenmedi.
    assert report.weapon_hard_negatives[0].false_alarms == 0


def test_render_report_includes_weapon_breakdown_section() -> None:
    report = EvalReport(
        overall=Metrics(0, 0, 0, None, None, None, None),
        by_type={},
        false_alarms_warning_or_above=0,
        total_hours=1.0,
        false_alarm_rate_per_camera_hour=0.0,
        avg_fps=10.0,
        weapon_recall_by_distance={"yakin": Metrics(1, 0, 0, None, 1.0, None, None)},
        weapon_recall_by_lighting={"gunduz": Metrics(1, 0, 0, None, 1.0, None, None)},
        weapon_hard_negatives=[HardNegativeResult("telefon", total=2, false_alarms=1)],
    )

    text = render_report(report)
    assert "Silah tespiti kirilimi" in text
    assert "yakin" in text
    assert "gunduz" in text
    assert "telefon" in text


def test_render_report_omits_weapon_section_when_no_weapon_data() -> None:
    report = EvalReport(
        overall=Metrics(0, 0, 0, None, None, None, None),
        by_type={},
        false_alarms_warning_or_above=0,
        total_hours=1.0,
        false_alarm_rate_per_camera_hour=0.0,
        avg_fps=10.0,
    )
    text = render_report(report)
    assert "Silah tespiti kirilimi" not in text
