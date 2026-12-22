"""Kisilere kamera basina ByteTrack ile track ID atar.

Poz modeli (`vision.inference`) kameralar arasinda paylasilabilir; takip
durumu ise her `PoseTracker` orneginde, yani kamera basina ayridir. Bu,
Ultralytics'in `model.track(persist=True)` yolunun yaptigini acikca yapar:
tespitler ByteTrack'e verilir, eslesen tespitler track ID ile dondurulur.

Track ID'ler yalnizca bu nesnenin yasam suresi boyunca bellekte tutulur;
diske yazilmaz ve hicbir kimlikle eslesmez (CLAUDE.md Bolum 3).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from safeschool.vision.inference import Device, Predictor, YoloPredictor
from safeschool.vision.pose_detector import PersonObservation, observations_from_result


def load_tracker_config(name: str = "bytetrack.yaml") -> IterableSimpleNamespace:
    return IterableSimpleNamespace(**YAML.load(check_yaml(name)))


class PoseTracker:
    """Poz tahmini + kamera basina ByteTrack."""

    def __init__(
        self,
        weights: str | None = None,
        conf: float = 0.5,
        device: Device = "auto",
        half: bool = False,
        *,
        predictor: Predictor | None = None,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        if predictor is None:
            if weights is None:
                raise ValueError("weights veya predictor verilmelidir")
            predictor = YoloPredictor(weights, conf=conf, device=device, half=half)
        self._predictor = predictor
        self._tracker = BYTETracker(args=load_tracker_config(tracker_config))

    def reset(self) -> None:
        """Takip durumunu sifirlar (yeni video/kaynak)."""
        self._tracker.reset()

    def track(
        self, image: np.ndarray, timestamp: float, frame_index: int
    ) -> list[PersonObservation]:
        result = self._apply_tracking(self._predictor.predict_one(image))
        height, width = image.shape[:2]
        return observations_from_result(result, timestamp, frame_index, width, height)

    def _apply_tracking(self, result: Any) -> Any:
        """Ultralytics `on_predict_postprocess_end` ile ayni eslestirme adimi."""
        boxes = result.boxes
        det = boxes.cpu().numpy()
        tracks = self._tracker.update(det, result.orig_img)
        if len(tracks) == 0:
            # Henuz dogrulanmamis yeni track'ler gizlenir (Ultralytics davranisi).
            if any(not t.is_activated for t in self._tracker.tracked_stracks):
                return result[:0]
            return result
        idx = tracks[:, -1].astype(int)
        tracked = result[idx]
        tracked.update(boxes=torch.as_tensor(tracks[:, :-1], device=boxes.data.device))
        return tracked
