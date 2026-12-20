"""Ultralytics'in yerlesik ByteTrack'i ile kisilere track ID atar.

Track ID'ler yalnizca bu nesnenin yasam suresi boyunca bellekte tutulur
(`persist=True`); diske yazilmaz ve hicbir kimlikle eslesmez
(CLAUDE.md Bolum 3).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from ultralytics import YOLO

from safeschool.vision.pose_detector import PersonObservation, observations_from_result


class PoseTracker:
    """YOLO-Pose + ByteTrack ile kareler arasinda tutarli track ID uretir."""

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

    def track(
        self, image: np.ndarray, timestamp: float, frame_index: int
    ) -> list[PersonObservation]:
        results = self._model.track(
            image,
            conf=self._conf,
            device=self._device,
            half=self._half,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        height, width = image.shape[:2]
        return observations_from_result(results[0], timestamp, frame_index, width, height)
