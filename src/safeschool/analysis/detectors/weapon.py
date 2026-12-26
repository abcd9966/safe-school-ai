"""El bolgesi kirpintilarinda silah/bicak tespiti (CLAUDE.md Bolum 2.1).

Diger dort dedektorden (intrusion/fall/crowd/fight) farkli olarak bu
dedektor TAM COZUNURLUKLU kareye erismek zorundadir (el kirpintisi almak
icin kacinilmaz) ve bu yuzden `BaseDetector` arayuzunu uygulamaz;
`Pipeline` tarafindan ayri bir adim olarak, kamera bazinda acilip
kapanabilir sekilde cagrilir (`detectors.weapon.enabled_cameras`).

Onem her zaman KRITIK'tir. Diger dedektorlerle ayni desen izlenir:
kosullar her tick'te yeniden degerlendirilir (naif, tekrar uretir);
zamansal dogrulama (k-of-n) ve cooldown alerts/manager.py'nin
sorumlulugundadir -- boylece silah icin de ayni, tutarli guven
mekanizmasi kullanilir.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.analysis.weapon_posture import ArmPostureTracker
from safeschool.vision.hand_crops import extract_hand_crops
from safeschool.vision.pose_detector import PersonObservation
from safeschool.vision.weapon_detector import WeaponDetectorProtocol


class WeaponDetector:
    def __init__(
        self,
        detector: WeaponDetectorProtocol,
        crop_size_ratio: float,
        keypoint_conf_threshold: float,
        enabled_cameras: Sequence[str],
        posture: ArmPostureTracker | None = None,
        posture_score_boost: float = 0.0,
        min_crop_px: int = 0,
    ) -> None:
        self._detector = detector
        self._crop_size_ratio = crop_size_ratio
        self._min_confidence = keypoint_conf_threshold
        self._enabled_cameras = frozenset(enabled_cameras)
        self._posture = posture
        self._posture_score_boost = posture_score_boost
        self._min_crop_px = min_crop_px

    def evaluate_frame(
        self,
        observations: Sequence[PersonObservation],
        frame_image: np.ndarray,
        camera_id: str,
        now: float,
    ) -> list[EventCandidate]:
        if camera_id not in self._enabled_cameras:
            return []

        if self._posture is not None:
            self._posture.update(list(observations), now)

        candidates: list[EventCandidate] = []
        for obs in observations:
            if obs.track_id is None:
                continue

            best_label: str | None = None
            best_confidence = 0.0
            best_crop = None
            for crop in extract_hand_crops(
                obs, frame_image, self._crop_size_ratio, self._min_confidence
            ):
                # Kucuk kirpintida silah ayirt edilemez; yanlis alarmlarin
                # cogu buradan gelir (uzak kisi, bulanik el). Bkz. min_crop_px.
                if min(crop.x2 - crop.x1, crop.y2 - crop.y1) < self._min_crop_px:
                    continue
                for detection in self._detector.detect(crop.image):
                    if detection.confidence > best_confidence:
                        best_label = detection.label
                        best_confidence = detection.confidence
                        best_crop = crop

            if best_label is None or best_crop is None:
                continue

            # Destekleyici durus sinyali: yalnizca mevcut bir tespitin skorunu
            # artirir, tespit yoksa hicbir zaman aday uretmez (Bolum 2.1, madde 4).
            arm_extended = self._posture is not None and self._posture.is_extended_and_steady(
                obs.track_id, best_crop.side
            )
            score = best_confidence
            if arm_extended:
                score = min(1.0, best_confidence + self._posture_score_boost)

            candidates.append(
                EventCandidate(
                    event_type=EventType.WEAPON,
                    severity=Severity.CRITICAL,
                    score=score,
                    camera_id=camera_id,
                    track_ids=(obs.track_id,),
                    timestamp=now,
                    details={
                        "label": best_label,
                        "detector_confidence": best_confidence,
                        "arm_extended": arm_extended,
                        "hand_side": best_crop.side,
                        "crop_x1": best_crop.x1,
                        "crop_y1": best_crop.y1,
                        "crop_x2": best_crop.x2,
                        "crop_y2": best_crop.y2,
                    },
                )
            )
        return candidates
