"""Sahipsiz birakilmis nesne (UNATTENDED) tespiti (CLAUDE.md Bolum 12.1, sira 4).

`VEHICLE`/`WEAPON` gibi tam kareye erismesi gereken bir dedektordur, bu
yuzden `BaseDetector` arayuzunu uygulamaz. COCO siniflarindan (varsayilan:
`backpack`, `handbag`, `suitcase`) birini `stationary_minutes` kadar AYNI
konumda tespit eden VE o anda `no_person_radius` icinde kimse olmayan bir
nesne icin aday uretir. CLAUDE.md'nin isaret ettigi cok yuksek yanlis alarm
riski nedeniyle yalnizca secili bolgelerde (`zones`) VE okul saati DISINDA
calisir; varsayilan onem BILGI'dir.

Araclardan farkli olarak burada "ayni nesne" sureklligi onemlidir (dwell
suresi olcmek icin); stok COCO modeli nesne ID'si vermedigi icin bu dedektor,
kendi icinde basit bir konum-yakinligi eslestirmesiyle (dedektorler arasi
STATE tutan tek istisna) "ayni nesne"yi kareler arasinda izler.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.intrusion import is_time_in_range
from safeschool.analysis.geometry import Point, foot_point, normalize_point, point_in_polygon
from safeschool.config import ZoneConfig
from safeschool.vision.object_detector import ObjectDetection, ObjectDetectorProtocol
from safeschool.vision.pose_detector import PersonObservation


@dataclass
class _StationaryObject:
    position: Point
    label: str
    first_seen: float
    last_seen: float


class UnattendedDetector:
    def __init__(
        self,
        detector: ObjectDetectorProtocol,
        zones: Sequence[ZoneConfig],
        school_hours: str,
        stationary_minutes: float,
        match_distance_ratio: float,
        no_person_radius: float,
        max_missed_s: float,
        labels: Sequence[str],
        keypoint_conf_threshold: float,
    ) -> None:
        self._detector = detector
        self._zones = list(zones)
        self._school_hours = school_hours
        self._stationary_s = stationary_minutes * 60.0
        self._match_distance_ratio = match_distance_ratio
        self._no_person_radius = no_person_radius
        self._max_missed_s = max_missed_s
        self._labels = frozenset(labels)
        self._min_confidence = keypoint_conf_threshold
        self._tracked: dict[int, _StationaryObject] = {}
        self._next_slot_id = 1

    def evaluate_frame(
        self,
        observations: Sequence[PersonObservation],
        frame_image: np.ndarray,
        camera_id: str,
        now: float,
    ) -> list[EventCandidate]:
        zones_for_camera = [zone for zone in self._zones if zone.camera_id == camera_id]
        if not zones_for_camera:
            return []
        if is_time_in_range(datetime.fromtimestamp(now), self._school_hours):
            # Okul saatinde devre disi (CLAUDE.md: "yalnizca ... okul saati
            # disinda etkinlestirilmeli"); bir onceki devre disinin kalinti
            # durumunu da bu gecisle temizle.
            self._tracked.clear()
            return []

        frame_height, frame_width = frame_image.shape[:2]
        detections = [d for d in self._detector.detect(frame_image) if d.label in self._labels]
        self._update_tracked_objects(detections, frame_width, frame_height, now)
        self._prune_stale_objects(now)

        people_points = [
            normalize_point(
                foot_point(obs, self._min_confidence), obs.frame_width, obs.frame_height
            )
            for obs in observations
        ]

        candidates: list[EventCandidate] = []
        for record in self._tracked.values():
            dwell = record.last_seen - record.first_seen
            if dwell < self._stationary_s:
                continue
            if self._person_nearby(record.position, people_points):
                continue
            zone = next(
                (z for z in zones_for_camera if point_in_polygon(record.position, z.polygon)),
                None,
            )
            if zone is None:
                continue
            candidates.append(
                EventCandidate(
                    event_type=EventType.UNATTENDED,
                    severity=Severity.INFO,
                    score=min(dwell / self._stationary_s, 1.0),
                    camera_id=camera_id,
                    track_ids=(),
                    timestamp=now,
                    zone_name=zone.name,
                    details={"label": record.label, "dwell_s": dwell},
                )
            )
        return candidates

    def _update_tracked_objects(
        self,
        detections: list[ObjectDetection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        matched_slots: set[int] = set()
        for detection in detections:
            point = normalize_point(detection.bottom_center, frame_width, frame_height)
            slot_id = self._find_match(point, matched_slots)
            if slot_id is None:
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._tracked[slot_id] = _StationaryObject(
                    position=point, label=detection.label, first_seen=now, last_seen=now
                )
            else:
                record = self._tracked[slot_id]
                record.position = point
                record.label = detection.label
                record.last_seen = now
            matched_slots.add(slot_id)

    def _find_match(self, point: Point, matched_slots: set[int]) -> int | None:
        best_slot: int | None = None
        best_dist = self._match_distance_ratio
        for slot_id, record in self._tracked.items():
            if slot_id in matched_slots:
                continue
            dist = math.hypot(point[0] - record.position[0], point[1] - record.position[1])
            if dist <= best_dist:
                best_dist = dist
                best_slot = slot_id
        return best_slot

    def _prune_stale_objects(self, now: float) -> None:
        stale = [
            slot_id
            for slot_id, record in self._tracked.items()
            if now - record.last_seen > self._max_missed_s
        ]
        for slot_id in stale:
            del self._tracked[slot_id]

    def _person_nearby(self, object_point: Point, people_points: list[Point]) -> bool:
        return any(
            math.hypot(object_point[0] - p[0], object_point[1] - p[1]) <= self._no_person_radius
            for p in people_points
        )
