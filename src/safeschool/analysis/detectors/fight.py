"""Yakin mesafede 2+ kisi, yuksek bilek/kol hizi ve sureklilik (FIGHT).

Dikkat: oyun oynama, kucaklasma veya kalabalik bir sohbet de yakin mesafede
hizli kol hareketi icerebilir (sakalasma/oyun ile karisma riski). Bu yuzden
tek bir karede esik asimi yetmez; `window_s` penceresi icinde en az
`min_duration_s` suresince yakinlik VE yuksek bilek hizinin birlikte
surmesi aranir. Esikler (proximity, wrist_speed, min_duration_s, window_s)
configs/default.yaml'da; sahada gozlemle ince ayar gerekir.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import keypoint_midpoint, normalized_distance, normalized_speed
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, PersonObservation

_WRIST_NAMES = ("left_wrist", "right_wrist")


class FightDetector(BaseDetector):
    def __init__(
        self,
        proximity: float,
        wrist_speed: float,
        min_duration_s: float,
        window_s: float,
        keypoint_conf_threshold: float,
    ) -> None:
        self._proximity = proximity
        self._wrist_speed = wrist_speed
        self._min_duration_s = min_duration_s
        self._window_s = window_s
        self._min_confidence = keypoint_conf_threshold

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        window_start = now - self._window_s

        for (id_a, history_a), (id_b, history_b) in combinations(tracks.items(), 2):
            duration = self._qualifying_duration(history_a, history_b, window_start)
            if duration >= self._min_duration_s:
                candidates.append(
                    EventCandidate(
                        event_type=EventType.FIGHT,
                        severity=Severity.WARNING,
                        score=min(duration / self._min_duration_s, 1.0),
                        camera_id=camera_id,
                        track_ids=(id_a, id_b),
                        timestamp=now,
                        details={"duration_s": duration},
                    )
                )
        return candidates

    def _qualifying_duration(
        self, history_a: TrackHistory, history_b: TrackHistory, window_start: float
    ) -> float:
        """`window_s` penceresi icinde, iki kisinin yakin VE en az birinin
        bilek hizinin yuksek oldugu ardisik araliklarin toplam suresi."""
        obs_a = [o for o in history_a.observations if o.timestamp >= window_start]
        obs_b = [o for o in history_b.observations if o.timestamp >= window_start]
        if len(obs_a) < 2 or not obs_b:
            return 0.0

        total = 0.0
        for prev_a, curr_a in zip(obs_a, obs_a[1:], strict=False):
            curr_b = _closest(obs_b, curr_a.timestamp)
            prev_b = _closest(obs_b, prev_a.timestamp)
            if curr_b is None or prev_b is None:
                continue

            if not self._are_close(curr_a, curr_b):
                continue

            # Yakinlik tek basina yetmez (oyun/sohbet de yakin olabilir);
            # en az birinin bilegi hizla hareket etmeli.
            fast = (
                self._max_wrist_speed(prev_a, curr_a) > self._wrist_speed
                or self._max_wrist_speed(prev_b, curr_b) > self._wrist_speed
            )
            if not fast:
                continue

            total += curr_a.timestamp - prev_a.timestamp
        return total

    def _are_close(self, obs_a: PersonObservation, obs_b: PersonObservation) -> bool:
        center_a = keypoint_midpoint(obs_a, "left_hip", "right_hip", self._min_confidence)
        center_b = keypoint_midpoint(obs_b, "left_hip", "right_hip", self._min_confidence)
        if center_a is None or center_b is None:
            return False
        avg_height = (obs_a.bbox.height + obs_b.bbox.height) / 2
        return normalized_distance(center_a, center_b, avg_height) <= self._proximity

    def _max_wrist_speed(self, prev: PersonObservation, curr: PersonObservation) -> float:
        speeds = []
        for name in _WRIST_NAMES:
            idx = COCO_KEYPOINT_NAMES.index(name)
            p_kp, c_kp = prev.keypoints[idx], curr.keypoints[idx]
            if p_kp.confidence < self._min_confidence or c_kp.confidence < self._min_confidence:
                continue
            speeds.append(
                normalized_speed(
                    (p_kp.x, p_kp.y),
                    prev.timestamp,
                    (c_kp.x, c_kp.y),
                    curr.timestamp,
                    curr.bbox.height,
                )
            )
        return max(speeds) if speeds else 0.0


def _closest(
    observations: Sequence[PersonObservation], at_time: float
) -> PersonObservation | None:
    if not observations:
        return None
    return min(observations, key=lambda obs: abs(obs.timestamp - at_time))
