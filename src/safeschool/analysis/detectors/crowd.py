"""Ani kalabalik toplanmasi (CROWD) tespiti.

Kisiler arasi mesafe (bbox yuksekligine normalize, CLAUDE.md Bolum 8) ile
"birlikte" sayilan kisiler bulunur (bagli bilesen / cluster). Bu kumenin
buyuklugu `rise_window_s` icinde `min_people` esiginin altindan ustune
ciktiginda CROWD uretilir; surekli buyuk kalabaliklar (artis olmadan)
tekrar tetiklemez.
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
        past_size, _ = self._largest_cluster_at(tracks, now - self._rise_window_s)

        if past_size < self._min_people and current_size >= self._min_people:
            score = current_size / self._min_people if self._min_people else 1.0
            return [
                EventCandidate(
                    event_type=EventType.CROWD,
                    severity=Severity.INFO,
                    score=min(score, 1.0),
                    camera_id=camera_id,
                    track_ids=tuple(current_ids),
                    timestamp=now,
                    details={"people": current_size, "previous_people": past_size},
                )
            ]
        return []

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
