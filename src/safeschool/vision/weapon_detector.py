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

from safeschool.vision.inference import Predictor, YoloPredictor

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
        *,
        predictor: Predictor | None = None,
    ) -> None:
        # Paylasilan (coklu kamera) model verilmezse kendi modelini yukler.
        self._predictor = predictor or YoloPredictor(weights, conf=conf, device=device, half=half)

    def detect(self, crop_image: np.ndarray) -> list[WeaponDetection]:
        if crop_image.size == 0:
            return []

        result = self._predictor.predict_one(crop_image)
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
