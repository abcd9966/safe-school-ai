"""Genel nesne tespiti (YOLO'nun hazir COCO siniflari) icin arayuz.

Poz modelinden (PoseDetector/PoseTracker) farkli olarak bu modul kisi
disindaki nesneleri (arac, sirt cantasi vb.) tanir. `VEHICLE` (CLAUDE.md
Bolum 2) ve ileride `UNATTENDED` (sirt cantasi/canta/bavul)
bu ortak altyapiyi kullanir.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from safeschool.vision.inference import Predictor, YoloPredictor


@dataclass(frozen=True)
class ObjectDetection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Nesnenin yerle temas noktasi tahmini (CLAUDE.md: ayak noktasina
        benzer sekilde, bolge poligonuyla karsilastirma icin)."""
        return ((self.x1 + self.x2) / 2, self.y2)


class ObjectDetectorProtocol(Protocol):
    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]: ...


class YoloObjectDetector:
    """Ultralytics YOLO'nun hazir COCO-80 siniflarini kullanan genel nesne dedektoru."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        conf: float = 0.4,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        half: bool = False,
        *,
        predictor: Predictor | None = None,
    ) -> None:
        # Paylasilan (coklu kamera) model verilmezse kendi modelini yukler.
        self._predictor = predictor or YoloPredictor(weights, conf=conf, device=device, half=half)

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        if frame_image.size == 0:
            return []

        result = self._predictor.predict_one(frame_image)
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = result.names
        detections: list[ObjectDetection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append(
                ObjectDetection(
                    label=names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections


class FrameCachedObjectDetector:
    """Ayni kare icin `detect()` sonucunu bellekte tutan sarmalayici.

    VEHICLE ve UNATTENDED ayni COCO modelini kullanir; bu sarmalayici sayesinde
    kare basina model yalnizca bir kez calisir. Onbellek anahtari karenin
    nesne kimligidir; son kareye referans tutuldugu icin `id()` yeniden
    kullanimi sorun olmaz.
    """

    def __init__(self, inner: ObjectDetectorProtocol) -> None:
        self._inner = inner
        self._last_frame: np.ndarray | None = None
        self._last_detections: list[ObjectDetection] = []

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        if self._last_frame is not frame_image:
            self._last_detections = self._inner.detect(frame_image)
            self._last_frame = frame_image
        return list(self._last_detections)


class ConfidenceFilteredDetector:
    """Paylasilan dedektorun ciktisini tuketicinin kendi guven esigine gore suzer."""

    def __init__(self, inner: ObjectDetectorProtocol, conf: float) -> None:
        self._inner = inner
        self._conf = conf

    def detect(self, frame_image: np.ndarray) -> list[ObjectDetection]:
        return [d for d in self._inner.detect(frame_image) if d.confidence >= self._conf]
