"""Duvar veya citten tirmanma tespiti (CLAUDE.md Bolum 12.1, sira 2).

Cit hatti, var olan bolge poligonlarindan (`zones`, ince bir poligon
olarak cizilebilir) biri olarak tanimlanir. Su kosullarin TUMU gerekir:
- Bilekler bas seviyesinin ustunde (tutunma/tirmanma durusu),
- Ayak noktasi, pencere icinde en az `min_duration_s` suresince, bbox
  yuksekligine gore normalize en az `min_rise_ratio` kadar yukseliyor,
- Ayak noktasi bolge poligonunun icinde.

Topu almak icin kisaca cite uzanma (bilekler yukarida ama yukselme yok
veya esigin altinda kalir) boylece CLIMB uretmez.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import foot_point, normalize_point, point_in_polygon
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.config import ZoneConfig
from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, PersonObservation


class ClimbDetector(BaseDetector):
    def __init__(
        self,
        zones: Sequence[ZoneConfig],
        min_duration_s: float,
        min_rise_ratio: float,
        keypoint_conf_threshold: float,
    ) -> None:
        self._zones = list(zones)
        self._min_duration_s = min_duration_s
        self._min_rise_ratio = min_rise_ratio
        self._min_confidence = keypoint_conf_threshold

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        zones_for_camera = [zone for zone in self._zones if zone.camera_id == camera_id]
        if not zones_for_camera:
            return []

        candidates: list[EventCandidate] = []
        for history in tracks.values():
            observations = list(history.observations)
            if len(observations) < 2:
                continue

            zone_name = self._find_climb_zone(observations, zones_for_camera)
            if zone_name is None:
                continue

            candidates.append(
                EventCandidate(
                    event_type=EventType.CLIMB,
                    severity=Severity.WARNING,
                    score=1.0,
                    camera_id=camera_id,
                    track_ids=(history.track_id,),
                    timestamp=observations[-1].timestamp,
                    zone_name=zone_name,
                )
            )
        return candidates

    def _wrists_above_head(self, obs: PersonObservation) -> bool:
        nose = obs.keypoints[COCO_KEYPOINT_NAMES.index("nose")]
        if nose.confidence < self._min_confidence:
            return False
        for name in ("left_wrist", "right_wrist"):
            wrist = obs.keypoints[COCO_KEYPOINT_NAMES.index(name)]
            if wrist.confidence >= self._min_confidence and wrist.y < nose.y:
                return True
        return False

    def _find_climb_zone(
        self, observations: Sequence[PersonObservation], zones: Sequence[ZoneConfig]
    ) -> str | None:
        last = observations[-1]
        if not self._wrists_above_head(last):
            return None

        last_foot = foot_point(last, self._min_confidence)
        last_point_norm = normalize_point(last_foot, last.frame_width, last.frame_height)
        zone = next((z for z in zones if point_in_polygon(last_point_norm, z.polygon)), None)
        if zone is None:
            return None

        window_start = last.timestamp - self._min_duration_s
        window = [obs for obs in observations if obs.timestamp >= window_start]
        if len(window) < 2:
            return None

        covered_duration = last.timestamp - window[0].timestamp
        if covered_duration < self._min_duration_s - 1e-9:
            # Track henuz min_duration_s kadar eski degil -> yeterli veri yok.
            return None

        first_foot = foot_point(window[0], self._min_confidence)
        rise = first_foot[1] - last_foot[1]  # y azaliyorsa (yukseliyorsa) pozitif
        if rise <= 0:
            return None

        rise_ratio = rise / last.bbox.height
        if rise_ratio < self._min_rise_ratio:
            return None

        return zone.name
