from __future__ import annotations

from datetime import datetime

import numpy as np

from safeschool.alerts.models import EventType, Severity
from safeschool.analysis.detectors.unattended import UnattendedDetector
from safeschool.config import ZoneConfig
from safeschool.vision.object_detector import ObjectDetection
from scripts.make_synthetic import standing_sequence

# standing_sequence (ve diger make_synthetic ureticileri) PersonObservation'lari
# DEFAULT_FRAME_WIDTH/HEIGHT = 640x480 ile uretir; ayni normalize koordinat
# uzayinda kalmak icin test karesi de bu boyutta olmalidir.
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)

ZONE = ZoneConfig(
    name="bahce",
    camera_id="bahce_1",
    polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
    active_hours="always",
)

# configs/default.yaml detectors.unattended
STATIONARY_MINUTES = 5.0
MATCH_DISTANCE_RATIO = 0.05
NO_PERSON_RADIUS = 0.15
MAX_MISSED_S = 2.0
SCHOOL_HOURS = "08:00-17:00"
AFTER_SCHOOL = datetime(2026, 1, 1, 20, 0).timestamp()
DURING_SCHOOL = datetime(2026, 1, 1, 10, 0).timestamp()

BAG_AT_CENTER = ObjectDetection(
    label="backpack", confidence=0.9, x1=310.0, y1=230.0, x2=330.0, y2=250.0
)


class _FakeObjectDetector:
    def __init__(self) -> None:
        self.detections: list[ObjectDetection] = []
        self.calls = 0

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        self.calls += 1
        return self.detections


def _make_detector(
    detector: _FakeObjectDetector,
    zones=(ZONE,),
    school_hours=SCHOOL_HOURS,
    stationary_minutes=STATIONARY_MINUTES,
    max_missed_s=MAX_MISSED_S,
):
    return UnattendedDetector(
        detector=detector,
        zones=zones,
        school_hours=school_hours,
        stationary_minutes=stationary_minutes,
        match_distance_ratio=MATCH_DISTANCE_RATIO,
        no_person_radius=NO_PERSON_RADIUS,
        max_missed_s=max_missed_s,
        labels=["backpack", "handbag", "suitcase"],
        keypoint_conf_threshold=0.3,
    )


def test_stationary_bag_without_person_triggers_after_threshold() -> None:
    fake = _FakeObjectDetector()
    fake.detections = [BAG_AT_CENTER]
    detector = _make_detector(fake, stationary_minutes=1.0)

    # Ilk gorulme (first_seen baz alinir).
    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)

    before_threshold = detector.evaluate_frame(
        [], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 30.0
    )
    assert before_threshold == []

    after_threshold = detector.evaluate_frame(
        [], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 61.0
    )
    assert len(after_threshold) == 1
    candidate = after_threshold[0]
    assert candidate.event_type == EventType.UNATTENDED
    assert candidate.severity == Severity.INFO
    assert candidate.zone_name == "bahce"
    assert candidate.track_ids == ()
    assert candidate.details["label"] == "backpack"


def test_bag_with_person_nearby_does_not_trigger() -> None:
    fake = _FakeObjectDetector()
    fake.detections = [BAG_AT_CENTER]
    detector = _make_detector(fake, stationary_minutes=1.0)

    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)

    # Kisi, cantanin (normalize ~0.5, 0.52) hemen yaninda (no_person_radius=0.15 icinde).
    nearby_person = standing_sequence(
        duration_s=0.1, center_x=325.0, foot_y=255.0, height=50.0
    )
    candidates = detector.evaluate_frame(
        nearby_person, FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 61.0
    )
    assert candidates == []


def test_during_school_hours_does_not_trigger_and_resets_state() -> None:
    fake = _FakeObjectDetector()
    fake.detections = [BAG_AT_CENTER]
    detector = _make_detector(fake, stationary_minutes=1.0)

    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)
    during_school = detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert during_school == []
    assert fake.calls == 1  # okul saatinde nesne dedektoru hic cagrilmamali


def test_non_unattended_label_is_ignored() -> None:
    fake = _FakeObjectDetector()
    fake.detections = [
        ObjectDetection(label="car", confidence=0.9, x1=45.0, y1=45.0, x2=55.0, y2=55.0)
    ]
    detector = _make_detector(fake, stationary_minutes=1.0)

    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)
    candidates = detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 61.0)
    assert candidates == []


def test_no_zones_for_camera_skips_detection_entirely() -> None:
    fake = _FakeObjectDetector()
    fake.detections = [BAG_AT_CENTER]
    detector = _make_detector(fake, zones=())

    candidates = detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)
    assert candidates == []
    assert fake.calls == 0


def test_bag_that_moves_between_frames_never_accumulates_dwell() -> None:
    fake = _FakeObjectDetector()
    detector = _make_detector(fake, stationary_minutes=1.0)

    positions = [10.0, 220.0, 430.0]
    for i, x in enumerate(positions):
        fake.detections = [
            ObjectDetection(label="backpack", confidence=0.9, x1=x, y1=230.0, x2=x + 20, y2=250.0)
        ]
        candidates = detector.evaluate_frame(
            [], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + i * 61.0
        )
        assert candidates == []  # her sefer farkli konum -> hep yeni "nesne"


def test_bag_missed_briefly_still_accumulates_dwell() -> None:
    fake = _FakeObjectDetector()
    detector = _make_detector(fake, stationary_minutes=1.0, max_missed_s=5.0)

    fake.detections = [BAG_AT_CENTER]
    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)

    fake.detections = []  # bir kare kaybedildi (oklüzyon), max_missed_s icinde
    missed = detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 2.0)
    assert missed == []

    fake.detections = [BAG_AT_CENTER]
    candidates = detector.evaluate_frame(
        [], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 61.0
    )
    assert len(candidates) == 1


def test_long_absence_forgets_the_object_and_dwell_restarts() -> None:
    fake = _FakeObjectDetector()
    detector = _make_detector(fake, stationary_minutes=1.0, max_missed_s=5.0)

    fake.detections = [BAG_AT_CENTER]
    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)

    fake.detections = []  # max_missed_s'den uzun bir sure gorunmuyor -> unutulur
    detector.evaluate_frame([], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 10.0)
    assert detector._tracked == {}

    fake.detections = [BAG_AT_CENTER]
    # Ayni yerde yeniden goruldu ama sureyi sifirdan basliyor, henuz esigi asmadi.
    candidates = detector.evaluate_frame(
        [], FRAME, camera_id="bahce_1", now=AFTER_SCHOOL + 30.0
    )
    assert candidates == []
