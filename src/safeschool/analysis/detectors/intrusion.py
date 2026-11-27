"""Yasak bolgeye / mesai disi giris tespiti.

Kisinin ayak noktasi tanimli bir bolge poligonunun icinde, bolge aktif
(saat cizelgesine uygun) ve en az `min_dwell_s` saniye surekli kaldiginda
INTRUSION aday olayi uretir (CLAUDE.md Bolum 2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from datetime import time as dt_time

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import foot_point, normalize_point, point_in_polygon
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.config import ZoneConfig


def is_time_in_range(now: datetime, active_hours: str) -> bool:
    """`active_hours`: "always" veya "HH:MM-HH:MM". Gece yarisini gecen
    araliklar (ornek: "22:00-06:00") desteklenir."""
    if active_hours == "always":
        return True

    start_str, end_str = active_hours.split("-")
    start = dt_time.fromisoformat(start_str)
    end = dt_time.fromisoformat(end_str)
    current = now.time()
    if start <= end:
        return start <= current <= end
    return current >= start or current <= end


class IntrusionDetector(BaseDetector):
    def __init__(
        self,
        zones: Sequence[ZoneConfig],
        min_dwell_s: float,
        keypoint_conf_threshold: float,
        severity: Severity = Severity.WARNING,
    ) -> None:
        self._zones = list(zones)
        self._min_dwell_s = min_dwell_s
        self._min_confidence = keypoint_conf_threshold
        self._severity = severity

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        now_dt = datetime.fromtimestamp(now)
        active_zones = [
            zone
            for zone in self._zones
            if zone.camera_id == camera_id and is_time_in_range(now_dt, zone.active_hours)
        ]
        if not active_zones:
            return candidates

        for history in tracks.values():
            if not history.observations:
                continue
            for zone in active_zones:
                dwell = self._continuous_dwell_seconds(history, zone)
                if dwell < self._min_dwell_s:
                    continue
                last = history.last
                candidates.append(
                    EventCandidate(
                        event_type=EventType.INTRUSION,
                        severity=self._severity,
                        score=min(dwell / self._min_dwell_s, 1.0),
                        camera_id=camera_id,
                        track_ids=(history.track_id,),
                        timestamp=last.timestamp,
                        zone_name=zone.name,
                        details={"dwell_s": dwell},
                    )
                )
        return candidates

    def _continuous_dwell_seconds(self, history: TrackHistory, zone: ZoneConfig) -> float:
        """Gecmisin sonundan geriye, ayak noktasi surekli poligon icindeyken
        gecen sureyi dondurur; su an disaridaysa 0 doner."""
        inside_since: float | None = None
        for obs in history.observations:
            point = normalize_point(
                foot_point(obs, self._min_confidence), obs.frame_width, obs.frame_height
            )
            if point_in_polygon(point, zone.polygon):
                if inside_since is None:
                    inside_since = obs.timestamp
            else:
                inside_since = None

        if inside_since is None:
            return 0.0
        return history.last.timestamp - inside_since
