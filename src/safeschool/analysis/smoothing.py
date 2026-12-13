"""Keypoint koordinatlari icin One-Euro adaptif alcak geciren filtre.

Durgun halde yuksek frekansli YOLO-Pose titremesini (jitter) bastirir,
hizli hareketlerde (dusme, yumruk vb.) ise kesme frekansini artirarak
gecikmeyi (lag) en aza indirir (CLAUDE.md Bolum 8 uyarinca hiz bbox
yuksekligine gore normalize edilir).
"""

from __future__ import annotations

import math
from dataclasses import replace

from safeschool.vision.pose_detector import Keypoint, PersonObservation


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter1D:
    """Tek boyutlu sinyaller icin One-Euro adaptif filtre."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 1.5,
        d_cutoff: float = 1.0,
        max_gap_s: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("min_cutoff ve d_cutoff sifirdan buyuk olmalidir")
        if beta < 0:
            raise ValueError("beta negatif olamaz")
        if max_gap_s <= 0:
            raise ValueError("max_gap_s sifirdan buyuk olmalidir")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._max_gap_s = max_gap_s
        self._last_x: float | None = None
        self._last_dx: float = 0.0
        self._last_t: float | None = None

    def reset(self) -> None:
        self._last_x = None
        self._last_dx = 0.0
        self._last_t = None

    def filter(self, value: float, timestamp: float, scale: float = 1.0) -> float:
        """Yeni olcumu filtreler; olcek (orn. bbox yuksekligi) hiz adaptasyonunu
        kamera mesafesinden bagimsiz tutar."""
        if (
            self._last_x is None
            or self._last_t is None
            or timestamp - self._last_t <= 0.0
            or timestamp - self._last_t > self._max_gap_s
        ):
            self._last_x = value
            self._last_dx = 0.0
            self._last_t = timestamp
            return value

        dt = timestamp - self._last_t
        dx = (value - self._last_x) / dt
        a_d = _alpha(self._d_cutoff, dt)
        edx = a_d * dx + (1.0 - a_d) * self._last_dx

        norm_speed = abs(edx) / max(scale, 1.0)
        cutoff = self._min_cutoff + self._beta * norm_speed
        a = _alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._last_x

        self._last_x = x_hat
        self._last_dx = edx
        self._last_t = timestamp
        return x_hat


class KeypointSmoother:
    """Bir kisi track'inin tum keypoint'lerini bagimsiz One-Euro filtreleriyle
    yumusatir. Dusuk guvenli keypoint'ler filtre durumunu kirletmez (sifirlar)."""

    def __init__(
        self,
        num_keypoints: int = 17,
        min_cutoff: float = 1.0,
        beta: float = 1.5,
        d_cutoff: float = 1.0,
        min_confidence: float = 0.3,
        max_gap_s: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._min_confidence = min_confidence
        self._max_gap_s = max_gap_s
        self._filters: list[tuple[OneEuroFilter1D, OneEuroFilter1D]] = []
        self._ensure_capacity(num_keypoints)

    def _ensure_capacity(self, count: int) -> None:
        while len(self._filters) < count:
            self._filters.append(
                (
                    OneEuroFilter1D(
                        min_cutoff=self._min_cutoff,
                        beta=self._beta,
                        d_cutoff=self._d_cutoff,
                        max_gap_s=self._max_gap_s,
                    ),
                    OneEuroFilter1D(
                        min_cutoff=self._min_cutoff,
                        beta=self._beta,
                        d_cutoff=self._d_cutoff,
                        max_gap_s=self._max_gap_s,
                    ),
                )
            )

    def smooth(self, observation: PersonObservation) -> PersonObservation:
        """Gozlemdeki guvenilir keypoint'leri yumusatilmis kopya ile dondurur."""
        self._ensure_capacity(len(observation.keypoints))
        scale = max(observation.bbox.height, 1.0)
        smoothed: list[Keypoint] = []

        for idx, kp in enumerate(observation.keypoints):
            fx, fy = self._filters[idx]
            if kp.confidence < self._min_confidence:
                fx.reset()
                fy.reset()
                smoothed.append(kp)
                continue
            sx = fx.filter(kp.x, observation.timestamp, scale=scale)
            sy = fy.filter(kp.y, observation.timestamp, scale=scale)
            smoothed.append(Keypoint(x=sx, y=sy, confidence=kp.confidence))

        return replace(observation, keypoints=tuple(smoothed))
