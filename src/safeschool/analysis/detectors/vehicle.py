"""Okul saatinde bahceye arac girisi tespiti (CLAUDE.md Bolum 12.1, sira 1).

Diger kisi-tabanli dedektorlerden (BaseDetector, keypoint/bbox gecmisi)
farkli olarak bu dedektor genel nesne tespitine (YOLO'nun hazir COCO
siniflari: car, truck, motorcycle, bus) dayanir ve kareye erismesi
gerekir; bu yuzden `weapon.py` ile ayni desende, Pipeline tarafindan
ayri bir adim olarak cagrilir.

Araclar kisiler gibi takip edilmez (track_id yok); bu yuzden ayni bolgede
tespit suren bir "giris" tek bir Event olarak kalir (AlertManager'in
cooldown'u), farkli bolgeler ise zone_name sayesinde ayri olaylar olarak
ele alinir (alerts/manager.py'nin olay anahtari bolgeyi de icerir).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.intrusion import is_time_in_range
from safeschool.analysis.geometry import normalize_point, point_in_polygon
from safeschool.config import ZoneConfig
from safeschool.vision.object_detector import ObjectDetectorProtocol

_VEHICLE_LABELS = frozenset({"car", "truck", "motorcycle", "bus"})


class VehicleDetector:
    def __init__(
        self,
        detector: ObjectDetectorProtocol,
        zones: Sequence[ZoneConfig],
        school_hours: str,
    ) -> None:
        self._detector = detector
        self._zones = list(zones)
        self._school_hours = school_hours

    def evaluate_frame(
        self, frame_image: np.ndarray, camera_id: str, now: float
    ) -> list[EventCandidate]:
        zones_for_camera = [zone for zone in self._zones if zone.camera_id == camera_id]
        if not zones_for_camera:
            return []
        if not is_time_in_range(datetime.fromtimestamp(now), self._school_hours):
            return []

        frame_height, frame_width = frame_image.shape[:2]
        candidates: list[EventCandidate] = []
        for detection in self._detector.detect(frame_image):
            if detection.label not in _VEHICLE_LABELS:
                continue

            point = normalize_point(detection.bottom_center, frame_width, frame_height)
            for zone in zones_for_camera:
                if not point_in_polygon(point, zone.polygon):
                    continue
                candidates.append(
                    EventCandidate(
                        event_type=EventType.VEHICLE,
                        severity=Severity.WARNING,
                        score=detection.confidence,
                        camera_id=camera_id,
                        track_ids=(),
                        timestamp=now,
                        zone_name=zone.name,
                        details={"label": detection.label},
                    )
                )
        return candidates
