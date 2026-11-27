"""Bilek keypoint'lerinden, tam cozunurluklu kareden, kisi boyuna gore
normalize el bolgesi kirpintilari uretir (CLAUDE.md Bolum 2.1).

Silah tespiti modulunun geri kalanindan farkli olarak bu modul kareye
(piksellere) erismek zorundadir; bu yuzden digerleri gibi yalnizca
keypoint/bbox dizileriyle calisan bir yardimci degildir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from safeschool.vision.pose_detector import COCO_KEYPOINT_NAMES, PersonObservation

_WRIST_NAMES: dict[str, str] = {"left": "left_wrist", "right": "right_wrist"}


@dataclass(frozen=True)
class HandCrop:
    side: Literal["left", "right"]
    image: np.ndarray
    center_x: float
    center_y: float
    size: int
    # Tam karedeki gercek kirpinti sinirlari (kenara yakinsa `size`den dar
    # olabilir); panelde kirpintiyi snapshot'tan yeniden turetmek icin.
    x1: int
    y1: int
    x2: int
    y2: int


def extract_hand_crops(
    observation: PersonObservation,
    frame_image: np.ndarray,
    crop_size_ratio: float,
    min_confidence: float,
) -> list[HandCrop]:
    """Guvenilir her bilek icin, kisi bbox yuksekligine gore normalize
    boyutta, kareye kirpilmis bir kare kirpinti dondurur. Guvensiz bilekler
    atlanir; sonuc listesi 0, 1 veya 2 eleman icerebilir."""
    frame_height, frame_width = frame_image.shape[:2]
    crop_size = max(int(observation.bbox.height * crop_size_ratio), 1)
    half = crop_size // 2

    crops: list[HandCrop] = []
    for side, keypoint_name in _WRIST_NAMES.items():
        wrist = observation.keypoints[COCO_KEYPOINT_NAMES.index(keypoint_name)]
        if wrist.confidence < min_confidence:
            continue

        x1 = max(int(wrist.x - half), 0)
        y1 = max(int(wrist.y - half), 0)
        x2 = min(int(wrist.x + half), frame_width)
        y2 = min(int(wrist.y + half), frame_height)
        if x2 <= x1 or y2 <= y1:
            continue

        crops.append(
            HandCrop(
                side=side,  # type: ignore[arg-type]
                image=frame_image[y1:y2, x1:x2],
                center_x=float(wrist.x),
                center_y=float(wrist.y),
                size=crop_size,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return crops
