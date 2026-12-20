"""WEAPON icin destekleyici durus sinyali (CLAUDE.md Bolum 2.1, madde 4).

"Kolun one uzatilip sabit tutulmasi" skoru artirabilir ama TEK BASINA ALARM
URETMEZ: yalnizca el kirpintisinda zaten bir silah tespiti varsa skora
eklenir. Sinyal yalnizca keypoint geometrisine dayanir; kisinin gorunusu,
kiyafeti veya yasi hesaba katilmaz (Bolum 2.1, Etik).

Kol uzatilmis sayilir: omuz-dirsek-bilek acisi >= `elbow_angle_deg` VE
omuz-bilek mesafesi >= `min_reach_ratio` x bbox yuksekligi.
Sabit sayilir: son `steady_frames` karede bilek hareketi (bbox yuksekligine
normalize) `max_wrist_motion_ratio`'yu asmaz.
"""

from __future__ import annotations

from collections import deque
from typing import Literal

from safeschool.analysis.geometry import joint_angle_degrees, normalized_distance
from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, PersonObservation

Side = Literal["left", "right"]

_ARM: dict[str, tuple[str, str, str]] = {
    "left": ("left_shoulder", "left_elbow", "left_wrist"),
    "right": ("right_shoulder", "right_elbow", "right_wrist"),
}


class ArmPostureTracker:
    def __init__(
        self,
        elbow_angle_deg: float,
        min_reach_ratio: float,
        steady_frames: int,
        max_wrist_motion_ratio: float,
        stale_after_s: float,
        min_confidence: float,
    ) -> None:
        self._elbow_angle_deg = elbow_angle_deg
        self._min_reach_ratio = min_reach_ratio
        self._steady_frames = steady_frames
        self._max_motion = max_wrist_motion_ratio
        self._stale_after_s = stale_after_s
        self._min_confidence = min_confidence
        # (track_id, side) -> (son goruldugu an, normalize bilek gecmisi)
        self._history: dict[tuple[int, str], tuple[float, deque[tuple[float, float]]]] = {}

    def update(self, observations: list[PersonObservation], now: float) -> None:
        """Her karede tum kisiler icin cagrilir (tespit olsun olmasin)."""
        for obs in observations:
            if obs.track_id is None or obs.bbox.height <= 0:
                continue
            for side in _ARM:
                key = (obs.track_id, side)
                if not self._is_extended(obs, side):
                    self._history.pop(key, None)
                    continue
                wrist_name = _ARM[side][2]
                wrist = obs.keypoints[COCO_KEYPOINT_NAMES.index(wrist_name)]
                point = (wrist.x / obs.bbox.height, wrist.y / obs.bbox.height)
                history = self._history.get(key, (now, deque(maxlen=self._steady_frames)))[1]
                history.append(point)
                self._history[key] = (now, history)

        stale = [k for k, (seen, _) in self._history.items() if now - seen > self._stale_after_s]
        for key in stale:
            del self._history[key]

    def is_extended_and_steady(self, track_id: int, side: Side) -> bool:
        entry = self._history.get((track_id, side))
        if entry is None:
            return False
        history = entry[1]
        if len(history) < self._steady_frames:
            return False
        first = history[0]
        return all(normalized_distance(first, p, 1.0) <= self._max_motion for p in history)

    def _is_extended(self, obs: PersonObservation, side: str) -> bool:
        shoulder_name, elbow_name, wrist_name = _ARM[side]
        angle = joint_angle_degrees(
            obs, shoulder_name, elbow_name, wrist_name, self._min_confidence
        )
        if angle is None or angle < self._elbow_angle_deg:
            return False
        shoulder = obs.keypoints[COCO_KEYPOINT_NAMES.index(shoulder_name)]
        wrist = obs.keypoints[COCO_KEYPOINT_NAMES.index(wrist_name)]
        reach = normalized_distance(
            (shoulder.x, shoulder.y), (wrist.x, wrist.y), obs.bbox.height
        )
        return reach >= self._min_reach_ratio
