"""Yakin mesafede 2+ kisi, yonlendirilmis/etkilesimli hizli bilek hareketi ve sureklilik (FIGHT).

El sallama veya yanindaki kisiye dogru olmayan yuksek kol hareketleri
(`direction_cos_threshold` / kutu temasi / karsilikli hiz) ile elenir;
`critical_duration_s` uzerinde suren kavgalar KRITIK onem seviyesine cikar
(CLAUDE.md Bolum 2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import combinations

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.detectors.base import BaseDetector
from safeschool.analysis.geometry import (
    Point,
    bbox_iou,
    keypoint_midpoint,
    normalized_distance,
    normalized_speed,
    point_in_bbox,
)
from safeschool.analysis.pose_fight_classifier import PoseFightVerifierProtocol
from safeschool.analysis.track_buffer import TrackHistory
from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, PersonObservation

_WRIST_INDICES = tuple(COCO_KEYPOINT_NAMES.index(name) for name in ("left_wrist", "right_wrist"))
_WRIST_CONTACT_MARGIN_RATIO = 0.05


class FightDetector(BaseDetector):
    def __init__(
        self,
        proximity: float,
        wrist_speed: float,
        min_duration_s: float,
        window_s: float,
        keypoint_conf_threshold: float,
        critical_duration_s: float = 5.0,
        direction_cos_threshold: float = 0.3,
        overlap_iou_threshold: float = 0.1,
        verifier: PoseFightVerifierProtocol | None = None,
        verifier_threshold: float = 0.5,
        require_overlapping_tracks: bool = False,
    ) -> None:
        self._proximity = proximity
        # Iki track'in gozlem araliklari hic kesismiyorsa (biri bitip digeri
        # basladiysa) bunlar ayni kisinin bolunmus takibidir (ornek: duserken ID
        # degisimi); "yan yana iki kisi" sayilip sahte FIGHT uretmemeli.
        self._require_overlapping_tracks = require_overlapping_tracks
        self._wrist_speed = wrist_speed
        self._min_duration_s = min_duration_s
        self._window_s = window_s
        self._min_confidence = keypoint_conf_threshold
        self._critical_duration_s = critical_duration_s
        self._direction_cos_threshold = direction_cos_threshold
        self._overlap_iou_threshold = overlap_iou_threshold
        self._verifier = verifier
        self._verifier_threshold = verifier_threshold

    def evaluate(
        self, tracks: Mapping[int, TrackHistory], camera_id: str, now: float
    ) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        window_start = now - self._window_s
        critical_window_s = max(self._window_s, self._critical_duration_s * 1.5)
        critical_start = now - critical_window_s

        for (id_a, history_a), (id_b, history_b) in combinations(tracks.items(), 2):
            duration = self._qualifying_duration(history_a, history_b, window_start)
            if duration < self._min_duration_s:
                continue

            sustained_duration = (
                self._qualifying_duration(history_a, history_b, critical_start)
                if critical_start < window_start
                else duration
            )
            score = min(duration / self._min_duration_s, 1.0)
            details: dict[str, float] = {
                "duration_s": duration,
                "sustained_duration_s": sustained_duration,
            }
            if self._verifier is not None:
                obs_a_win = [o for o in history_a.observations if o.timestamp >= window_start]
                obs_b_win = [o for o in history_b.observations if o.timestamp >= window_start]
                prob = self._verifier.predict_fight_probability(obs_a_win, obs_b_win)
                if prob < self._verifier_threshold:
                    continue
                score = prob
                details["verifier_prob"] = prob

            severity = (
                Severity.CRITICAL
                if sustained_duration >= self._critical_duration_s
                else Severity.WARNING
            )
            candidates.append(
                EventCandidate(
                    event_type=EventType.FIGHT,
                    severity=severity,
                    score=score,
                    camera_id=camera_id,
                    track_ids=(id_a, id_b),
                    timestamp=now,
                    details=details,
                )
            )
        return candidates

    def _qualifying_duration(
        self, history_a: TrackHistory, history_b: TrackHistory, window_start: float
    ) -> float:
        """`window_start` sonrasi pencerede, iki kisinin yakin VE etkilesimli
        hizli bilek hareketinin birlikte surdugu araliklarin toplam suresi."""
        obs_a = [o for o in history_a.observations if o.timestamp >= window_start]
        obs_b = [o for o in history_b.observations if o.timestamp >= window_start]
        if len(obs_a) < 2 or not obs_b:
            return 0.0
        if self._require_overlapping_tracks and (
            obs_a[-1].timestamp < obs_b[0].timestamp or obs_b[-1].timestamp < obs_a[0].timestamp
        ):
            return 0.0  # iki kisi hicbir anda birlikte gorulmedi

        total = 0.0
        for prev_a, curr_a in zip(obs_a, obs_a[1:], strict=False):
            curr_b = _closest(obs_b, curr_a.timestamp)
            prev_b = _closest(obs_b, prev_a.timestamp)
            if curr_b is None or prev_b is None:
                continue

            if not self._are_close(curr_a, curr_b):
                continue

            avg_height = (curr_a.bbox.height + curr_b.bbox.height) / 2
            a_fast, a_interacts = self._fast_wrist_interacts(prev_a, curr_a, curr_b, avg_height)
            b_fast, b_interacts = self._fast_wrist_interacts(prev_b, curr_b, curr_a, avg_height)
            bboxes_overlap = bbox_iou(curr_a.bbox, curr_b.bbox) >= self._overlap_iou_threshold

            qualifies = (
                (a_fast and b_fast)
                or a_interacts
                or b_interacts
                or ((a_fast or b_fast) and bboxes_overlap)
            )
            if not qualifies:
                continue

            total += curr_a.timestamp - prev_a.timestamp
        return total

    def _are_close(self, obs_a: PersonObservation, obs_b: PersonObservation) -> bool:
        center_a = keypoint_midpoint(
            obs_a, "left_hip", "right_hip", self._min_confidence, allow_single=True
        )
        center_b = keypoint_midpoint(
            obs_b, "left_hip", "right_hip", self._min_confidence, allow_single=True
        )
        if center_a is None or center_b is None:
            return False
        avg_height = (obs_a.bbox.height + obs_b.bbox.height) / 2
        return normalized_distance(center_a, center_b, avg_height) <= self._proximity

    def _torso_center(self, obs: PersonObservation) -> Point:
        shoulder = keypoint_midpoint(
            obs, "left_shoulder", "right_shoulder", self._min_confidence, allow_single=True
        )
        hip = keypoint_midpoint(
            obs, "left_hip", "right_hip", self._min_confidence, allow_single=True
        )
        if shoulder is not None and hip is not None:
            return ((shoulder[0] + hip[0]) / 2, (shoulder[1] + hip[1]) / 2)
        if shoulder is not None:
            return shoulder
        if hip is not None:
            return hip
        return ((obs.bbox.x1 + obs.bbox.x2) / 2, (obs.bbox.y1 + obs.bbox.y2) / 2)

    def _fast_wrist_interacts(
        self,
        prev_actor: PersonObservation,
        curr_actor: PersonObservation,
        curr_target: PersonObservation,
        avg_height: float,
    ) -> tuple[bool, bool]:
        """(hizli_bilek_var, hedefe_yonelik_veya_temas_var) ikilisini dondurur."""
        is_fast = False
        is_directed_or_contact = False
        target_torso = self._torso_center(curr_target)
        margin = _WRIST_CONTACT_MARGIN_RATIO * avg_height

        for idx in _WRIST_INDICES:
            p_kp, c_kp = prev_actor.keypoints[idx], curr_actor.keypoints[idx]
            if p_kp.confidence < self._min_confidence or c_kp.confidence < self._min_confidence:
                continue
            speed = normalized_speed(
                (p_kp.x, p_kp.y),
                prev_actor.timestamp,
                (c_kp.x, c_kp.y),
                curr_actor.timestamp,
                curr_actor.bbox.height,
            )
            if speed <= self._wrist_speed:
                continue

            is_fast = True
            if point_in_bbox((c_kp.x, c_kp.y), curr_target.bbox, margin=margin) or point_in_bbox(
                (p_kp.x, p_kp.y), curr_target.bbox, margin=margin
            ):
                is_directed_or_contact = True
                continue

            vx = c_kp.x - p_kp.x
            vy = c_kp.y - p_kp.y
            tx = target_torso[0] - p_kp.x
            ty = target_torso[1] - p_kp.y
            v_norm = math.hypot(vx, vy)
            t_norm = math.hypot(tx, ty)
            if v_norm > 1e-6 and t_norm > 1e-6:
                cos_angle = (vx * tx + vy * ty) / (v_norm * t_norm)
                if cos_angle >= self._direction_cos_threshold:
                    is_directed_or_contact = True

        return is_fast, is_directed_or_contact


def _closest(
    observations: Sequence[PersonObservation], at_time: float
) -> PersonObservation | None:
    if not observations:
        return None
    return min(observations, key=lambda obs: abs(obs.timestamp - at_time))
