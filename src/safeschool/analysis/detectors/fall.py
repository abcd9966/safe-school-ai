"""Dusme (FALL) ve ardindan yerde hareketsiz kalma (IMMOBILE) tespiti.

Govde acisi, bbox en/boy orani ve kalca noktasinin dusey hizi birlikte
degerlendirilir; cokme/oturma gibi govde dik kalan durumlar FALL
uretmez (CLAUDE.md ornegi: "yere comelen veya oturan kisi FALL uretmemeli").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import (
    bbox_aspect_ratio,
    keypoint_midpoint,
    normalized_speed,
    torso_angle_degrees,
    vertical_drop_speed,
)
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation

# Kalca noktasinin normalize hizi bu oranin altindaysa "hareketsiz" sayilir.
# hip_drop_speed esiginin kucuk bir kesri: dusme anindaki hizli hareketten
# acikca ayrilir, bunun icin ayri bir config alani gerekmez.
_STILL_SPEED_RATIO = 0.1


class FallDetector(BaseDetector):
    def __init__(
        self,
        torso_angle_deg: float,
        aspect_ratio: float,
        hip_drop_speed: float,
        immobile_seconds: float,
        keypoint_conf_threshold: float,
    ) -> None:
        self._torso_angle_deg = torso_angle_deg
        self._aspect_ratio = aspect_ratio
        self._hip_drop_speed = hip_drop_speed
        self._immobile_seconds = immobile_seconds
        self._min_confidence = keypoint_conf_threshold

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        for history in tracks.values():
            observations = list(history.observations)
            if len(observations) < 2:
                continue

            fall_at = self._find_fall_moment(observations)
            if fall_at is None:
                continue

            candidates.append(
                EventCandidate(
                    event_type=EventType.FALL,
                    severity=Severity.WARNING,
                    score=1.0,
                    camera_id=camera_id,
                    track_ids=(history.track_id,),
                    timestamp=fall_at,
                )
            )

            if self._is_immobile_since(observations, fall_at):
                candidates.append(
                    EventCandidate(
                        event_type=EventType.IMMOBILE,
                        severity=Severity.CRITICAL,
                        score=1.0,
                        camera_id=camera_id,
                        track_ids=(history.track_id,),
                        timestamp=observations[-1].timestamp,
                    )
                )
        return candidates

    def _find_fall_moment(self, observations: Sequence[PersonObservation]) -> float | None:
        """Govde acisi+aspect orani esigini asan VE o anda kalcanin hizla
        dustugu bir an varsa zaman damgasini, yoksa None dondurur."""
        for prev, curr in zip(observations, observations[1:], strict=False):
            angle = torso_angle_degrees(curr, self._min_confidence)
            if angle is None or angle < self._torso_angle_deg:
                continue
            if bbox_aspect_ratio(curr.bbox) < self._aspect_ratio:
                continue

            prev_hip = keypoint_midpoint(prev, "left_hip", "right_hip", self._min_confidence)
            curr_hip = keypoint_midpoint(curr, "left_hip", "right_hip", self._min_confidence)
            if prev_hip is None or curr_hip is None:
                continue

            speed = vertical_drop_speed(
                prev_hip[1], prev.timestamp, curr_hip[1], curr.timestamp, curr.bbox.height
            )
            if speed >= self._hip_drop_speed:
                return curr.timestamp
        return None

    def _is_immobile_since(
        self, observations: Sequence[PersonObservation], since: float
    ) -> bool:
        window = [obs for obs in observations if obs.timestamp >= since]
        if len(window) < 2:
            return False
        if window[-1].timestamp - window[0].timestamp < self._immobile_seconds:
            return False

        still_speed_limit = self._hip_drop_speed * _STILL_SPEED_RATIO
        for prev, curr in zip(window, window[1:], strict=False):
            prev_hip = keypoint_midpoint(prev, "left_hip", "right_hip", self._min_confidence)
            curr_hip = keypoint_midpoint(curr, "left_hip", "right_hip", self._min_confidence)
            if prev_hip is None or curr_hip is None:
                continue
            speed = normalized_speed(
                prev_hip, prev.timestamp, curr_hip, curr.timestamp, curr.bbox.height
            )
            if speed > still_speed_limit:
                return False
        return True
