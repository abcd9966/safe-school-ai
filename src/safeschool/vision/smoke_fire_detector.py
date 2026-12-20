"""Duman/alev tespiti icin arayuz (CLAUDE.md Bolum 12.1, sira 5).

El kirpintisi gerektiren WEAPON'in aksine duman/alev tam kare uzerinde
calisir (bir kisiye bagli degildir). Hazir YOLO COCO siniflari bunu
bilmedigi icin ozel egitilmis bir model gerekir (bkz. scripts/train_smoke_fire.py,
D-Fire gibi acik bir veri setiyle -- lisans kullanmadan once kontrol edilir).
Henuz egitilmis bir model agirligi olmasa da sistemin geri kalani calisir:
`SmokeFireDetectorProtocol`'u uygulayan herhangi bir nesne (gercek YOLO
modeli veya testteki sahte bir dedektor) `analysis/detectors/smoke_fire.py`'ye
enjekte edilebilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from ultralytics import YOLO

SmokeFireLabel = Literal["smoke", "fire"]


@dataclass(frozen=True)
class SmokeFireDetection:
    label: SmokeFireLabel
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class SmokeFireDetectorProtocol(Protocol):
    def detect(self, frame_image: np.ndarray) -> list[SmokeFireDetection]: ...


class YoloSmokeFireDetector:
    """Ultralytics YOLO tabanli, tam kare uzerinde calisan dedektor.

    Model siniflarinin `smoke`/`fire` adlariyla egitilmis olmasi beklenir
    (bkz. scripts/train_smoke_fire.py). Model agirligi config'den
    (`detectors.smoke_fire.model_weights`) gelir.
    """

    def __init__(
        self,
        weights: str,
        conf: float,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        half: bool = False,
    ) -> None:
        self._model = YOLO(weights)
        self._conf = conf
        self._device = None if device == "auto" else device
        self._half = half  # FP16 yalnizca CUDA'da etkilidir

    def detect(self, frame_image: np.ndarray) -> list[SmokeFireDetection]:
        if frame_image.size == 0:
            return []

        results = self._model.predict(
            frame_image, conf=self._conf, device=self._device, half=self._half, verbose=False
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = result.names
        detections: list[SmokeFireDetection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append(
                SmokeFireDetection(
                    label=names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections
