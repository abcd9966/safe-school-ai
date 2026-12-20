"""El kirpintilarinda silah/bicak tespiti icin arayuz (CLAUDE.md Bolum 2.1).

Henuz egitilmis bir model agirligi olmasa da sistemin geri kalani calisir:
`WeaponDetectorProtocol`'u uygulayan herhangi bir nesne (gercek YOLO modeli
veya testteki sahte bir dedektor) `analysis/detectors/weapon.py`'ye
enjekte edilebilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from ultralytics import YOLO

WeaponLabel = Literal["handgun", "long_gun", "knife"]


@dataclass(frozen=True)
class WeaponDetection:
    label: WeaponLabel
    confidence: float


class WeaponDetectorProtocol(Protocol):
    def detect(self, crop_image: np.ndarray) -> list[WeaponDetection]: ...


class YoloWeaponDetector:
    """Ultralytics YOLO tabanli, el kirpintilari uzerinde calisan dedektor.

    Model siniflarinin `handgun`/`long_gun`/`knife` adlariyla egitilmis
    olmasi beklenir (bkz. scripts/train_weapon.py). Model agirligi
    config'den (`detectors.weapon.model_weights`) gelir.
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

    def detect(self, crop_image: np.ndarray) -> list[WeaponDetection]:
        if crop_image.size == 0:
            return []

        results = self._model.predict(
            crop_image, conf=self._conf, device=self._device, half=self._half, verbose=False
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = result.names
        detections: list[WeaponDetection] = []
        for box in result.boxes:
            detections.append(
                WeaponDetection(
                    label=names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                )
            )
        return detections
