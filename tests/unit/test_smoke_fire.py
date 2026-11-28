from __future__ import annotations

import numpy as np

from safeschool.alerts.models import EventType, Severity
from safeschool.analysis.detectors.smoke_fire import SmokeFireDetector
from safeschool.vision.smoke_fire_detector import SmokeFireDetection

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


class _FakeSmokeFireDetector:
    def __init__(self, detections: list[SmokeFireDetection]) -> None:
        self._detections = detections
        self.calls = 0

    def detect(self, frame_image: np.ndarray) -> list[SmokeFireDetection]:
        self.calls += 1
        return self._detections


def test_fire_detection_produces_critical_candidate() -> None:
    fake = _FakeSmokeFireDetector(
        [SmokeFireDetection(label="fire", confidence=0.88, x1=1.0, y1=2.0, x2=3.0, y2=4.0)]
    )
    detector = SmokeFireDetector(detector=fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=10.0)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_type == EventType.SMOKE_FIRE
    assert candidate.severity == Severity.CRITICAL
    assert candidate.track_ids == ()
    assert candidate.score == 0.88
    assert candidate.timestamp == 10.0
    assert candidate.details["label"] == "fire"
    assert candidate.details["x1"] == 1.0


def test_no_detection_produces_no_candidate() -> None:
    fake = _FakeSmokeFireDetector([])
    detector = SmokeFireDetector(detector=fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=0.0)
    assert candidates == []


def test_multiple_detections_produce_multiple_candidates() -> None:
    fake = _FakeSmokeFireDetector(
        [
            SmokeFireDetection(label="smoke", confidence=0.6, x1=0.0, y1=0.0, x2=5.0, y2=5.0),
            SmokeFireDetection(label="fire", confidence=0.9, x1=10.0, y1=10.0, x2=15.0, y2=15.0),
        ]
    )
    detector = SmokeFireDetector(detector=fake)

    candidates = detector.evaluate_frame(FRAME, camera_id="bahce_1", now=0.0)

    assert len(candidates) == 2
    assert {c.details["label"] for c in candidates} == {"smoke", "fire"}


def test_detector_is_called_once_per_frame() -> None:
    fake = _FakeSmokeFireDetector([])
    detector = SmokeFireDetector(detector=fake)

    detector.evaluate_frame(FRAME, camera_id="bahce_1", now=0.0)
    detector.evaluate_frame(FRAME, camera_id="bahce_1", now=1.0)
    assert fake.calls == 2
