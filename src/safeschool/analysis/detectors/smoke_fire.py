"""Duman/alev belirtisi (SMOKE_FIRE) tespiti (CLAUDE.md Bolum 12.1, sira 5).

`VEHICLE`/`WEAPON` gibi tam kareye erismesi gereken bir dedektordur, bu
yuzden `BaseDetector` arayuzunu uygulamaz. Belirli bir bolgeyle veya kisiyle
sinirli degildir (yangin/duman herhangi bir yerde olusabilir); bu yuzden
`zones` kullanmaz.

CLAUDE.md'nin istedigi "birkac saniyelik sureklilik" kontrolu burada
AYRICA uygulanmaz: diger naif dedektorlerle (VEHICLE, WEAPON) aynı desen
izlenir -- kosul her tick'te yeniden degerlendirilir ve aday yeniden
uretilir; zamansal dogrulama (k-of-n) ve cooldown `alerts/manager.py`'nin
sorumlulugundadir. Onem her zaman KRITIK'tir ve insan dogrulamasi gerekir
(sistem kendisi 112 aramaz, CLAUDE.md madde 6).
"""

from __future__ import annotations

import numpy as np

from safeschool.alerts.models import EventCandidate, EventType, Severity
from safeschool.vision.smoke_fire_detector import SmokeFireDetectorProtocol


class SmokeFireDetector:
    def __init__(self, detector: SmokeFireDetectorProtocol) -> None:
        self._detector = detector

    def evaluate_frame(
        self, frame_image: np.ndarray, camera_id: str, now: float
    ) -> list[EventCandidate]:
        candidates: list[EventCandidate] = []
        for detection in self._detector.detect(frame_image):
            candidates.append(
                EventCandidate(
                    event_type=EventType.SMOKE_FIRE,
                    severity=Severity.CRITICAL,
                    score=detection.confidence,
                    camera_id=camera_id,
                    track_ids=(),
                    timestamp=now,
                    details={
                        "label": detection.label,
                        "x1": detection.x1,
                        "y1": detection.y1,
                        "x2": detection.x2,
                        "y2": detection.y2,
                    },
                )
            )
        return candidates
