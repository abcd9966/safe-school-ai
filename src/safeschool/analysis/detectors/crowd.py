"""Ani kalabalik toplanmasi (CROWD) tespiti.

Kisiler arasi mesafe (bbox yuksekligine normalize, CLAUDE.md Bolum 8) ile
yogunluk tabanli kume (DBSCAN benzeri cekirdek nokta: en az `min_neighbors`
komsu) bulunur; boylece tek sira kantin kuyrugu gibi zincirleme dizilimler
yanlis alarm uretmez. Ayrica zil saatlerinde (`bell_times`) kisi sayisi esigi
`bell_time_people_multiplier` ile yukselebilir ve canli akista pencere
icindeki minimum kume boyutu kare basina O(1) gecmisten izlenir.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import combinations

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.detectors.intrusion import is_time_in_range
from safeschool.analysis.geometry import Point, foot_point, normalized_distance
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import PersonObservation

_COLD_START_BUCKET_S = 0.25


class CrowdDetector(BaseDetector):
    def __init__(
        self,
        min_people: int,
        radius: float,
        rise_window_s: float,
        keypoint_conf_threshold: float,
        min_neighbors: int = 3,
        bell_times: Sequence[str] = (),
        bell_time_people_multiplier: float = 1.5,
        max_observation_gap_s: float = 0.5,
    ) -> None:
        self._min_people = min_people
        # Bir track'in o anda "orada" sayilmasi icin en yakin gozlemin en fazla
        # bu kadar uzakta olmasi gerekir. Kaybolan (biten) track'lerin son
        # gozlemi tamponda kaldigi icin, bu sinir olmadan oturum icinde parcalanan
        # takipler hayalet kisi olarak sayilir ve yanlis CROWD uretir.
        self._max_observation_gap_s = max_observation_gap_s
        self._radius = radius
        self._rise_window_s = rise_window_s
        self._min_confidence = keypoint_conf_threshold
        self._min_neighbors = min_neighbors
        self._bell_times = list(bell_times)
        self._bell_time_people_multiplier = bell_time_people_multiplier
        self._size_history: dict[str, deque[tuple[float, int]]] = {}
        self._first_eval_time: dict[str, float] = {}

    def set_bell_times(self, bell_times: Sequence[str]) -> None:
        """Calisirken zil/teneffus pencerelerini gunceller (overrides yeniden yukleme)."""
        self._bell_times = list(bell_times)

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        current_size, current_ids = self._largest_cluster_at(tracks, now)
        history = self._record_history(camera_id, now, current_size)

        effective_min_people = self._effective_min_people(now)
        if current_size < effective_min_people:
            return []

        window_start = now - self._rise_window_s
        min_size_in_window = min(size for _, size in history)
        if self._first_eval_time[camera_id] > window_start:
            min_from_tracks = self._min_cluster_size_in_window(tracks, window_start, now)
            min_size_in_window = min(min_size_in_window, min_from_tracks)

        if min_size_in_window >= effective_min_people:
            return []  # surekli kalabalik: yakin zamanda bir yukselis yok

        score = current_size / effective_min_people if effective_min_people else 1.0
        return [
            EventCandidate(
                event_type=EventType.CROWD,
                severity=Severity.INFO,
                score=min(score, 1.0),
                camera_id=camera_id,
                track_ids=tuple(current_ids),
                timestamp=now,
                details={
                    "people": current_size,
                    "effective_min_people": effective_min_people,
                    "min_people_in_window": min_size_in_window,
                },
            )
        ]

    def _effective_min_people(self, now: float) -> int:
        if self._bell_times:
            now_dt = datetime.fromtimestamp(now)
            if any(is_time_in_range(now_dt, window) for window in self._bell_times):
                return math.ceil(self._min_people * self._bell_time_people_multiplier)
        return self._min_people

    def _record_history(
        self, camera_id: str, now: float, current_size: int
    ) -> deque[tuple[float, int]]:
        history = self._size_history.setdefault(camera_id, deque())
        if history and now < history[-1][0]:
            history.clear()
            self._first_eval_time[camera_id] = now

        if camera_id not in self._first_eval_time:
            self._first_eval_time[camera_id] = now

        if history and abs(now - history[-1][0]) <= 1e-9:
            history[-1] = (now, current_size)
        else:
            history.append((now, current_size))

        cutoff = now - self._rise_window_s
        while history and history[0][0] < cutoff - 1e-9:
            history.popleft()
        return history

    def _min_cluster_size_in_window(
        self, tracks: Mapping[int, TrackHistory], window_start: float, now: float
    ) -> int:
        bucketed_times: dict[int, float] = {}
        for history in tracks.values():
            for obs in history.observations:
                if window_start <= obs.timestamp <= now:
                    bucket = int(round((obs.timestamp - window_start) / _COLD_START_BUCKET_S))
                    bucketed_times.setdefault(bucket, obs.timestamp)

        sample_times = {window_start, now, *bucketed_times.values()}
        sizes = [self._largest_cluster_at(tracks, t)[0] for t in sample_times]
        return min(sizes) if sizes else 0

    def _largest_cluster_at(
        self, tracks: Mapping[int, TrackHistory], at_time: float
    ) -> tuple[int, list[int]]:
        points: dict[int, Point] = {}
        heights: dict[int, float] = {}
        for track_id, history in tracks.items():
            obs = self._closest_observation(history, at_time, self._max_observation_gap_s)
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

        eff_min_neighbors = min(self._min_neighbors, max(1, self._min_people - 1))
        core_nodes = {tid for tid, nbrs in adjacency.items() if len(nbrs) >= eff_min_neighbors}
        if not core_nodes:
            return 0, []

        visited_cores: set[int] = set()
        best: list[int] = []
        for core in core_nodes:
            if core in visited_cores:
                continue
            core_component = self._core_component(core, core_nodes, adjacency, visited_cores)
            cluster_set = set(core_component)
            for node in core_component:
                cluster_set.update(adjacency[node])
            if len(cluster_set) > len(best):
                best = sorted(cluster_set)
        return len(best), best

    @staticmethod
    def _core_component(
        start: int,
        core_nodes: set[int],
        adjacency: dict[int, set[int]],
        visited: set[int],
    ) -> list[int]:
        stack = [start]
        visited.add(start)
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor in core_nodes and neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        return component

    @staticmethod
    def _closest_observation(
        history: TrackHistory, at_time: float, max_gap_s: float
    ) -> PersonObservation | None:
        """`at_time`'a en yakin gozlemi dondurur; track o anda henuz
        baslamamissa (ilk gozlem at_time'dan sonraysa) veya en yakin gozlem
        `max_gap_s`den uzaksa (track bitmis/kaybolmus) None doner."""
        observations = history.observations
        if not observations or observations[0].timestamp > at_time + 1e-6:
            return None
        closest = min(observations, key=lambda obs: abs(obs.timestamp - at_time))
        if abs(closest.timestamp - at_time) > max_gap_s + 1e-6:
            return None
        return closest
