from __future__ import annotations

from datetime import datetime

import numpy as np

from safeschool.alerts.models import EventType, Severity
from safeschool.analysis.detectors.vehicle import VehicleDetector
from safeschool.config import ZoneConfig
from safeschool.vision.object_detector import ObjectDetection

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)

ZONE = ZoneConfig(
    name="bahce",
    camera_id="bahce_1",
    polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
    active_hours="always",
)

INSIDE_ZONE_BOX = ObjectDetection(label="car", confidence=0.9, x1=20.0, y1=20.0, x2=40.0, y2=30.0)
OUTSIDE_ZONE_BOX = ObjectDetection(label="car", confidence=0.9, x1=80.0, y1=80.0, x2=90.0, y2=90.0)

SCHOOL_HOURS = "08:00-17:00"
DURING_SCHOOL = datetime(2026, 1, 1, 10, 0).timestamp()
AFTER_SCHOOL = datetime(2026, 1, 1, 20, 0).timestamp()


class _FakeObjectDetector:
    def __init__(self, detections: list[ObjectDetection]) -> None:
        self._detections = detections
        self.calls = 0

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        self.calls += 1
        return self._detections


def _make_detector(detector: _FakeObjectDetector, zones=(ZONE,), school_hours=SCHOOL_HOURS):
    return VehicleDetector(detector=detector, zones=zones, school_hours=school_hours)


def test_vehicle_inside_zone_during_school_hours_triggers() -> None:
    fake = _FakeObjectDetector([INSIDE_ZONE_BOX])
    detector = _make_detector(fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type == EventType.VEHICLE
    assert candidate.severity == Severity.WARNING
    assert candidate.zone_name == "bahce"
    assert candidate.track_ids == ()
    assert candidate.score == 0.9
    assert candidate.details["label"] == "car"


def test_vehicle_outside_zone_does_not_trigger() -> None:
    fake = _FakeObjectDetector([OUTSIDE_ZONE_BOX])
    detector = _make_detector(fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert candidates == []


def test_vehicle_inside_zone_outside_school_hours_does_not_trigger() -> None:
    fake = _FakeObjectDetector([INSIDE_ZONE_BOX])
    detector = _make_detector(fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=AFTER_SCHOOL)
    assert candidates == []


def test_non_vehicle_object_is_ignored() -> None:
    person = ObjectDetection(label="person", confidence=0.95, x1=20.0, y1=20.0, x2=30.0, y2=30.0)
    fake = _FakeObjectDetector([person])
    detector = _make_detector(fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert candidates == []


def test_no_zones_for_camera_skips_detection_entirely() -> None:
    fake = _FakeObjectDetector([INSIDE_ZONE_BOX])
    detector = _make_detector(fake, zones=())

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert candidates == []
    assert fake.calls == 0  # bolge yoksa nesne dedektoru hic cagrilmamali


def test_multiple_vehicles_only_matching_zone_counted() -> None:
    fake = _FakeObjectDetector([INSIDE_ZONE_BOX, OUTSIDE_ZONE_BOX])
    detector = _make_detector(fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert len(candidates) == 1


def test_multiple_zones_vehicle_matches_correct_one() -> None:
    other_zone = ZoneConfig(
        name="otopark",
        camera_id="bahce_1",
        polygon=[(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)],
        active_hours="always",
    )
    fake = _FakeObjectDetector([INSIDE_ZONE_BOX])
    detector = _make_detector(fake, zones=(ZONE, other_zone))

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=DURING_SCHOOL)
    assert len(candidates) == 1
    assert candidates[0].zone_name == "bahce"
