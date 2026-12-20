"""Ultralytics YOLO-Pose ile kisi bbox'i ve keypoint cikarir.

Disariya kutuphaneden bagimsiz `PersonObservation` dataclass'i verilir;
analiz katmani (CLAUDE.md Bolum 4) Ultralytics'e dogrudan bagli olmaz ve
yalnizca bu dataclass'lar uzerinde calisir. `track_id` disinda hicbir
kimlik bilgisi tasinmaz.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from ultralytics import YOLO

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Iskelet cizimi ve gelecekteki geometri hesaplari (Faz 3) icin COCO-17
# keypoint indeksleri arasindaki standart baglantilar.
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),  # bas
    (5, 6),  # omuzlar
    (5, 7), (7, 9),  # sol kol
    (6, 8), (8, 10),  # sag kol
    (5, 11), (6, 12),  # omuz-kalca
    (11, 12),  # kalcalar
    (11, 13), (13, 15),  # sol bacak
    (12, 14), (14, 16),  # sag bacak
)


@dataclass(frozen=True)
class Keypoint:
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class PersonObservation:
    """Tek bir karede tespit edilen bir kisi.

    `track_id` oturum icinde gecicidir, kalici saklanmaz ve hicbir kimlikle
    eslesmez. Piksel/keypoint disinda hicbir kisisel bilgi tutulmaz.

    `frame_width`/`frame_height`, bolge poligonlarinin (CLAUDE.md Bolum 8)
    normalize [0,1] koordinatlarina donusturme icin analiz katmaninca
    kullanilir (Faz 3, intrusion.py).
    """

    track_id: int | None
    bbox: BoundingBox
    keypoints: tuple[Keypoint, ...]
    score: float
    timestamp: float
    frame_index: int
    frame_width: int
    frame_height: int


def _to_numpy(value: Any) -> np.ndarray:
    """Torch tensor, numpy array veya duz listeyi numpy array'e cevirir."""
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def observations_from_result(
    result: Any,
    timestamp: float,
    frame_index: int,
    frame_width: int,
    frame_height: int,
) -> list[PersonObservation]:
    """Ultralytics `Results` nesnesini `PersonObservation` listesine cevirir.

    `result.boxes` veya `result.keypoints` bos/None ise bos liste doner.
    Bu fonksiyon yalnizca duck-typing ile beklenen oznitelikleri (`xyxy`,
    `conf`, `id`, `xy`) kullanir; gercek Ultralytics nesnesi veya testteki
    sahte bir nesne ile calisabilir.
    """
    boxes = result.boxes
    keypoints = result.keypoints
    if boxes is None or keypoints is None or len(boxes) == 0:
        return []

    boxes_xyxy = _to_numpy(boxes.xyxy)
    scores = _to_numpy(boxes.conf)
    track_ids = _to_numpy(boxes.id) if boxes.id is not None else None

    keypoints_xy = _to_numpy(keypoints.xy)
    if keypoints.conf is not None:
        keypoints_conf = _to_numpy(keypoints.conf)
    else:
        keypoints_conf = np.ones(keypoints_xy.shape[:2], dtype=np.float32)

    observations: list[PersonObservation] = []
    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = (float(v) for v in boxes_xyxy[i])
        kps = tuple(
            Keypoint(x=float(kx), y=float(ky), confidence=float(kc))
            for (kx, ky), kc in zip(keypoints_xy[i], keypoints_conf[i], strict=True)
        )
        observations.append(
            PersonObservation(
                track_id=int(track_ids[i]) if track_ids is not None else None,
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                keypoints=kps,
                score=float(scores[i]),
                timestamp=timestamp,
                frame_index=frame_index,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        )
    return observations


class PoseDetector:
    """Tek karede, takip olmadan kisi + poz tespiti yapar."""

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

    def detect(
        self, image: np.ndarray, timestamp: float, frame_index: int
    ) -> list[PersonObservation]:
        results = self._model.predict(
            image, conf=self._conf, device=self._device, half=self._half, verbose=False
        )
        height, width = image.shape[:2]
        return observations_from_result(results[0], timestamp, frame_index, width, height)
