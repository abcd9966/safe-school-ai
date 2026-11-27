"""Ani kalabalik toplanmasi (CROWD) tespiti.

Kisiler arasi mesafe (bbox yuksekligine normalize, CLAUDE.md Bolum 8) ile
"birlikte" sayilan kisiler bulunur (bagli bilesen / cluster). Su anki kume
`min_people` esigini karsiliyor VE son `rise_window_s` icinde kume
buyuklugunun esigin altinda oldugu bir an varsa (yani bu yakin zamanda
olusmus bir kalabalik, surekli var olan bir kalabalik degil) aday uretilir.

Bu aday, yukselis `rise_window_s` penceresinden cikana kadar HER
degerlendirmede tekrar uretilir (tek seferlik bir "darbe" degil); zamansal
dogrulama (k-of-n) ve tekrarlari bastirma (cooldown) alerts/manager.py'nin
(Faz 4) sorumlulugundadir.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import Point, foot_point, normalized_distance
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation


class CrowdDetector(BaseDetector):
    def __init__(
        self,
        min_people: int,
        radius: float,
        rise_window_s: float,
        keypoint_conf_threshold: float,
    ) -> None:
        self._min_people = min_people
        self._radius = radius
        self._rise_window_s = rise_window_s
        self._min_confidence = keypoint_conf_threshold

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        current_size, current_ids = self._largest_cluster_at(tracks, now)
        if current_size < self._min_people:
            return []

        window_start = now - self._rise_window_s
        min_size_in_window = self._min_cluster_size_in_window(tracks, window_start, now)
        if min_size_in_window >= self._min_people:
            return []  # surekli kalabalik: yakin zamanda bir yukselis yok

        score = current_size / self._min_people if self._min_people else 1.0
        return [
            EventCandidate(
                event_type=EventType.CROWD,
                severity=Severity.INFO,
                score=min(score, 1.0),
                camera_id=camera_id,
                track_ids=tuple(current_ids),
                timestamp=now,
                details={"people": current_size, "min_people_in_window": min_size_in_window},
            )
        ]

    def _min_cluster_size_in_window(
        self, tracks: Mapping[int, TrackHistory], window_start: float, now: float
    ) -> int:
        sample_times = {window_start, now}
        for history in tracks.values():
            for obs in history.observations:
                if window_start <= obs.timestamp <= now:
                    sample_times.add(obs.timestamp)

        sizes = [self._largest_cluster_at(tracks, t)[0] for t in sample_times]
        return min(sizes) if sizes else 0

    def _largest_cluster_at(
        self, tracks: Mapping[int, TrackHistory], at_time: float
    ) -> tuple[int, list[int]]:
        points: dict[int, Point] = {}
        heights: dict[int, float] = {}
        for track_id, history in tracks.items():
            obs = self._closest_observation(history, at_time)
            if obs is None:
                continue
            points[track_id] = foot_point(obs, self._min_confidence)
            heights[track_id] = obs.bbox.height

        adjacency: dict[int, set[int]] = {tid: set() for tid in points}
        for a, b in combinations(points, 2):
            avg_height = (heights[a] + heights[b]) / 2
            if normalized_distance(points[a], points[b], avg_height) <= self._radius:
                adjacency[a].add(b)
                adjacency[b].add(a)

        visited: set[int] = set()
        best: list[int] = []
        for track_id in points:
            if track_id in visited:
                continue
            cluster = self._connected_component(track_id, adjacency, visited)
            if len(cluster) > len(best):
                best = cluster
        return len(best), best

    @staticmethod
    def _connected_component(
        start: int, adjacency: dict[int, set[int]], visited: set[int]
    ) -> list[int]:
        stack = [start]
        visited.add(start)
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        return component

    @staticmethod
    def _closest_observation(
        history: TrackHistory, at_time: float
    ) -> PersonObservation | None:
        """`at_time`'a en yakin gozlemi dondurur; track o anda henuz
        baslamamissa (ilk gozlem at_time'dan sonraysa) None doner."""
        observations = history.observations
        if not observations or observations[0].timestamp > at_time + 1e-6:
            return None
        return min(observations, key=lambda obs: abs(obs.timestamp - at_time))
