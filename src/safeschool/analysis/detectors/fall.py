"""Dusme (FALL) ve ardindan yerde hareketsiz kalma (IMMOBILE) tespiti.

Iki asamali zamansal dogrulama kullanir: kisa bir `fall_window_s` penceresi
icinde hizli kalca dususu (`hip_drop_speed`, dusme oncesi dik boya gore
normalize) VE ardindan yerde yatay/cokmus durus (`torso_angle_deg` +
`aspect_ratio` veya kamera ekseninde dusme icin `height_collapse_ratio`).
Cokme/oturma gibi govde dik kalan durumlar FALL uretmez (CLAUDE.md).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import (
    Point,
    bbox_aspect_ratio,
    keypoint_midpoint,
    normalized_distance,
    normalized_speed,
    torso_angle_degrees,
    vertical_drop_speed,
)
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation

# Kalca noktasinin normalize hizi bu oranin altindaysa "hareketsiz" sayilir.
_STILL_SPEED_RATIO = 0.1


class FallDetector(BaseDetector):
    def __init__(
        self,
        torso_angle_deg: float,
        aspect_ratio: float,
        hip_drop_speed: float,
        immobile_seconds: float,
        keypoint_conf_threshold: float,
        fall_window_s: float = 1.5,
        height_collapse_ratio: float = 0.5,
        immobile_max_displacement: float = 0.15,
    ) -> None:
        self._torso_angle_deg = torso_angle_deg
        self._aspect_ratio = aspect_ratio
        self._hip_drop_speed = hip_drop_speed
        self._immobile_seconds = immobile_seconds
        self._min_confidence = keypoint_conf_threshold
        self._fall_window_s = fall_window_s
        self._height_collapse_ratio = height_collapse_ratio
        self._immobile_max_displacement = immobile_max_displacement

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

    def _hip_point(self, observation: PersonObservation) -> Point | None:
        return keypoint_midpoint(
            observation, "left_hip", "right_hip", self._min_confidence, allow_single=True
        )

    def _body_point(self, observation: PersonObservation) -> Point:
        hip = self._hip_point(observation)
        if hip is not None:
            return hip
        bbox = observation.bbox
        return ((bbox.x1 + bbox.x2) / 2, (bbox.y1 + bbox.y2) / 2)

    def _is_collapsed_posture(self, observation: PersonObservation, ref_height: float) -> bool:
        angle = torso_angle_degrees(observation, self._min_confidence)
        if angle is None:
            return False
        if (
            angle >= self._torso_angle_deg
            and bbox_aspect_ratio(observation.bbox) >= self._aspect_ratio
        ):
            return True
        if (
            ref_height > 0.0
            and (observation.bbox.height / ref_height) <= self._height_collapse_ratio
            and angle >= self._torso_angle_deg * 0.5
        ):
            return True
        return False

    def _has_rapid_drop(self, window: Sequence[PersonObservation], ref_height: float) -> bool:
        if len(window) < 2 or ref_height <= 0.0:
            return False

        earliest = window[0]
        min_hip_obs = earliest
        min_hip_y = self._body_point(earliest)[1]
        prev_obs = earliest
        prev_y = min_hip_y

        for obs in window[1:]:
            curr_y = self._body_point(obs)[1]
            step_ref = max(prev_obs.bbox.height, obs.bbox.height, 1.0)
            if (
                vertical_drop_speed(prev_y, prev_obs.timestamp, curr_y, obs.timestamp, step_ref)
                >= self._hip_drop_speed
            ):
                return True
            if (
                vertical_drop_speed(
                    min_hip_y, min_hip_obs.timestamp, curr_y, obs.timestamp, ref_height
                )
                >= self._hip_drop_speed
            ):
                return True
            if curr_y < min_hip_y:
                min_hip_y = curr_y
                min_hip_obs = obs
            prev_obs = obs
            prev_y = curr_y

        return False

    def _find_fall_moment(self, observations: Sequence[PersonObservation]) -> float | None:
        """`fall_window_s` penceresi icinde hizli bir kalca dususu VE ardindan
        yatay/cokmus durus kosulunun saglandigi ilk ani dondurur."""
        for i in range(1, len(observations)):
            curr = observations[i]
            window = [
                obs
                for obs in observations[: i + 1]
                if curr.timestamp - obs.timestamp <= self._fall_window_s
            ]
            if len(window) < 2:
                continue

            ref_height = max(obs.bbox.height for obs in window)
            if ref_height <= 0.0:
                continue
            if not self._is_collapsed_posture(curr, ref_height):
                continue
            if self._has_rapid_drop(window, ref_height):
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

        # Yerdeyken bbox yuksekligi kuculur; gurultu buyumesini onlemek icin
        # gozlem gecmisindeki en buyuk govde uzunluguyla normalize edilir.
        ref_height = max(max(obs.bbox.height, obs.bbox.width) for obs in observations)
        if ref_height <= 0.0:
            return False

        last = window[-1]
        last_angle = torso_angle_degrees(last, self._min_confidence)
        if (
            last_angle is not None
            and last_angle < self._torso_angle_deg * 0.5
            and bbox_aspect_ratio(last.bbox) < self._aspect_ratio
            and (last.bbox.height / ref_height) > self._height_collapse_ratio
        ):
            return False

        hips: list[tuple[float, Point]] = []
        for obs in window:
            hip = self._hip_point(obs)
            if hip is not None:
                hips.append((obs.timestamp, hip))
        if len(hips) < 2:
            return False

        med_x = statistics.median(p[0] for _, p in hips)
        med_y = statistics.median(p[1] for _, p in hips)
        dists = sorted(normalized_distance(p, (med_x, med_y), ref_height) for _, p in hips)
        p90_idx = int(0.9 * (len(dists) - 1))
        if dists[p90_idx] > self._immobile_max_displacement:
            return False

        speeds = [
            normalized_speed(p1, t1, p2, t2, ref_height)
            for (t1, p1), (t2, p2) in zip(hips, hips[1:], strict=False)
            if t2 > t1
        ]
        still_speed_limit = self._hip_drop_speed * _STILL_SPEED_RATIO
        if speeds and statistics.median(speeds) > still_speed_limit:
            return False

        return True
