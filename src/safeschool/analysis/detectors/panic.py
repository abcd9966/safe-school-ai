"""Ani dagilma / kosusma (PANIC) tespiti (CLAUDE.md Bolum 12.1, sira 3).

Iki kosul BIRLIKTE gerekir:
- Takip edilen kisilerin ortalama hizinda, kisa bir referans penceresine
  (`reference_window_s`) gore ani bir artis (`speed_increase_ratio`),
- Kisilerin hareket yonlerinin ortak bir merkezden (anlik konumlarinin
  agirlik merkezi) DISA dogru acilmasi (`divergence_ratio`).

Sadece hiz artisi (ornek: hep beraber aynı yone kosma) veya sadece
yakinlasma (ornek: aynı kapiya kosusma) PANIC uretmez; CLAUDE.md'nin
belirttigi "ortak bir noktadan disa dogru acilma" imzasi arar.

Zil saatlerinde (`bell_times`) esik kasitli olarak yukseltilir
(`bell_time_speed_multiplier`): teneffus baslangici/bitisi dogal olarak
benzer bir hiz artisi yaratir, bu yanlis alarm riskini CLAUDE.md acikca
isaret eder.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.detectors.intrusion import is_time_in_range
from safeschool.analysis.geometry import Point, foot_point, normalized_speed
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation


class PanicDetector(BaseDetector):
    def __init__(
        self,
        reference_window_s: float,
        speed_increase_ratio: float,
        min_people: int,
        divergence_ratio: float,
        min_reference_speed: float,
        bell_times: list[str],
        bell_time_speed_multiplier: float,
        keypoint_conf_threshold: float,
    ) -> None:
        self._reference_window_s = reference_window_s
        self._speed_increase_ratio = speed_increase_ratio
        self._min_people = min_people
        self._divergence_ratio = divergence_ratio
        self._min_reference_speed = min_reference_speed
        self._bell_times = list(bell_times)
        self._bell_time_speed_multiplier = bell_time_speed_multiplier
        self._min_confidence = keypoint_conf_threshold

    def set_bell_times(self, bell_times: Sequence[str]) -> None:
        """Calisirken zil/teneffus pencerelerini gunceller (overrides yeniden yukleme)."""
        self._bell_times = list(bell_times)

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        now_start = now - self._reference_window_s
        before_start = now - 2 * self._reference_window_s
        before_end = now_start

        positions: dict[int, Point] = {}
        velocities: dict[int, Point] = {}
        speeds_now: list[float] = []
        speeds_before: list[float] = []

        for track_id, history in tracks.items():
            speed_now = self._avg_speed_in_window(history, now_start, now)
            speed_before = self._avg_speed_in_window(history, before_start, before_end)
            if speed_now is None or speed_before is None:
                continue

            last = history.last
            prev = self._observation_before(history, last.timestamp)
            if prev is None:
                continue

            positions[track_id] = foot_point(last, self._min_confidence)
            prev_point = foot_point(prev, self._min_confidence)
            positions_now = positions[track_id]
            velocities[track_id] = (
                positions_now[0] - prev_point[0],
                positions_now[1] - prev_point[1],
            )
            speeds_now.append(speed_now)
            speeds_before.append(speed_before)

        if len(positions) < self._min_people:
            return []

        avg_now = sum(speeds_now) / len(speeds_now)
        avg_before = sum(speeds_before) / len(speeds_before)
        avg_before_effective = max(avg_before, self._min_reference_speed)

        threshold = self._speed_increase_ratio
        now_dt = datetime.fromtimestamp(now)
        if self._is_bell_time(now_dt):
            threshold *= self._bell_time_speed_multiplier

        if avg_now / avg_before_effective < threshold:
            return []

        outward_ratio = self._outward_ratio(positions, velocities)
        if outward_ratio < self._divergence_ratio:
            return []

        return [
            EventCandidate(
                event_type=EventType.PANIC,
                severity=Severity.WARNING,
                score=min(avg_now / avg_before_effective / threshold, 1.0),
                camera_id=camera_id,
                track_ids=tuple(positions),
                timestamp=now,
                details={
                    "avg_speed_now": avg_now,
                    "avg_speed_before": avg_before,
                    "outward_ratio": outward_ratio,
                },
            )
        ]

    def _is_bell_time(self, now_dt: datetime) -> bool:
        return any(is_time_in_range(now_dt, window) for window in self._bell_times)

    def _avg_speed_in_window(
        self, history: TrackHistory, start: float, end: float
    ) -> float | None:
        window = [obs for obs in history.observations if start <= obs.timestamp <= end]
        if len(window) < 2:
            return None

        speeds = []
        for prev, curr in zip(window, window[1:], strict=False):
            prev_point = foot_point(prev, self._min_confidence)
            curr_point = foot_point(curr, self._min_confidence)
            speeds.append(
                normalized_speed(
                    prev_point, prev.timestamp, curr_point, curr.timestamp, curr.bbox.height
                )
            )
        return sum(speeds) / len(speeds)

    @staticmethod
    def _observation_before(
        history: TrackHistory, timestamp: float
    ) -> PersonObservation | None:
        before = [obs for obs in history.observations if obs.timestamp < timestamp]
        return before[-1] if before else None

    @staticmethod
    def _outward_ratio(
        positions: Mapping[int, Point], velocities: Mapping[int, Point]
    ) -> float:
        centroid_x = sum(p[0] for p in positions.values()) / len(positions)
        centroid_y = sum(p[1] for p in positions.values()) / len(positions)

        moving_count = 0
        outward_count = 0
        for track_id, pos in positions.items():
            vel = velocities[track_id]
            if math.hypot(*vel) <= 1e-6:
                continue
            moving_count += 1
            to_point = (pos[0] - centroid_x, pos[1] - centroid_y)
            dot = to_point[0] * vel[0] + to_point[1] * vel[1]
            if dot > 0:
                outward_count += 1

        if moving_count == 0:
            return 0.0
        return outward_count / moving_count
