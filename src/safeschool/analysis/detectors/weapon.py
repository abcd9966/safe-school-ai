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
    ) -> None:
        self._detector = detector
        self._crop_size_ratio = crop_size_ratio
        self._min_confidence = keypoint_conf_threshold
        self._enabled_cameras = frozenset(enabled_cameras)

    def evaluate_frame(
        self,
        observations: Sequence[PersonObservation],
        frame_image: np.ndarray,
        camera_id: str,
        now: float,
    ) -> list[EventCandidate]:
        if camera_id not in self._enabled_cameras:
            return []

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
                for detection in self._detector.detect(crop.image):
                    if detection.confidence > best_confidence:
                        best_label = detection.label
                        best_confidence = detection.confidence
                        best_crop = crop

            if best_label is None or best_crop is None:
                continue

            candidates.append(
                EventCandidate(
                    event_type=EventType.WEAPON,
                    severity=Severity.CRITICAL,
                    score=best_confidence,
                    camera_id=camera_id,
                    track_ids=(obs.track_id,),
                    timestamp=now,
                    details={
                        "label": best_label,
                        "hand_side": best_crop.side,
                        "crop_x1": best_crop.x1,
                        "crop_y1": best_crop.y1,
                        "crop_x2": best_crop.x2,
                        "crop_y2": best_crop.y2,
                    },
                )
            )
        return candidates
