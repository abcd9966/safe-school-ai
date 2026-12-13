"""Yasak bolgeye / mesai disi giris tespiti.

Kisinin ayak noktasi tanimli bir bolge poligonunun icinde, bolge aktif
(saat ve gun cizelgesine uygun) ve en az `min_dwell_s` saniye (sinirdaki
kisa karelik titremeler `max_gap_s` icinde tolere edilir) kaldiginda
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


def _in_clock_range(current: dt_time, clock_range: str) -> bool:
    start_str, end_str = clock_range.split("-")
    start = dt_time.fromisoformat(start_str)
    end = dt_time.fromisoformat(end_str)
    if start <= end:
        return start <= current <= end
    return current >= start or current <= end


def is_time_in_range(now: datetime, active_hours: str) -> bool:
    """Saat ve gun cizelgesi eslesmesini kontrol eder.

    Desteklenen bicimler:
    - `"always"`
    - `"HH:MM-HH:MM"` (gece yarisi gecen araliklar dahil, orn. `"22:00-06:00"`)
    - `"weekdays HH:MM-HH:MM"` (Pazartesi-Cuma)
    - `"weekends"` veya `"weekends HH:MM-HH:MM"` (Cumartesi-Pazar)
    - `"off_hours HH:MM-HH:MM"` (hafta sonu tum gun VEYA hafta ici bu aralik disi)
    """
    spec = active_hours.strip()
    if spec == "always":
        return True

    is_weekend = now.weekday() >= 5
    current = now.time()

    if spec == "weekends":
        return is_weekend
    if spec.startswith("weekdays "):
        return not is_weekend and _in_clock_range(current, spec.split(maxsplit=1)[1])
    if spec.startswith("weekends "):
        return is_weekend and _in_clock_range(current, spec.split(maxsplit=1)[1])
    if spec.startswith("off_hours "):
        if is_weekend:
            return True
        return not _in_clock_range(current, spec.split(maxsplit=1)[1])

    return _in_clock_range(current, spec)


class IntrusionDetector(BaseDetector):
    def __init__(
        self,
        zones: Sequence[ZoneConfig],
        min_dwell_s: float,
        keypoint_conf_threshold: float,
        severity: Severity = Severity.WARNING,
        max_gap_s: float = 0.3,
    ) -> None:
        self._zones = list(zones)
        self._min_dwell_s = min_dwell_s
        self._min_confidence = keypoint_conf_threshold
        self._severity = severity
        self._max_gap_s = max_gap_s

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
        """Gecmisin sonundan geriye, ayak noktasi poligon icinde kaldigi sureyi
        dondurur; `max_gap_s` icindeki kisa sinir titremelerini tolere eder.
        Son gozlem disaridaysa 0 doner."""
        inside_since: float | None = None
        last_inside_at: float | None = None
        outside_since: float | None = None

        for obs in history.observations:
            point = normalize_point(
                foot_point(obs, self._min_confidence), obs.frame_width, obs.frame_height
            )
            if point_in_polygon(point, zone.polygon):
                if (
                    outside_since is not None
                    and last_inside_at is not None
                    and (obs.timestamp - last_inside_at) > self._max_gap_s
                ):
                    inside_since = obs.timestamp
                elif inside_since is None:
                    inside_since = obs.timestamp
                last_inside_at = obs.timestamp
                outside_since = None
            else:
                if outside_since is None:
                    outside_since = obs.timestamp
                if (
                    last_inside_at is not None
                    and (obs.timestamp - last_inside_at) > self._max_gap_s
                ):
                    inside_since = None
                    last_inside_at = None

        if outside_since is not None or inside_since is None:
            return 0.0
        return history.last.timestamp - inside_since
