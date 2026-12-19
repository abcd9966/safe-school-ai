"""Takipten bagimsiz, grup merkezli iskelet hacmi ile kavga siniflandirma.

Neden (RWF-2000 val teshisi, 2026-12-19):
- Kavgada kisiler birbirini kapatir; ByteTrack kimlikleri parcalanir
  (kavga videolarinda 3 kisiye ~6 track, medyan track omru ~1 sn). Kisi
  CIFTINE dayanan kural/dogrulayici ve alarm anahtari bu yuzden kirilir.
- Bu modul track kimligi KULLANMAZ: bir pencerede, bir etkilesim grubunun
  bolgesine dusen TUM tespitlerin keypoint'leri, bolgeye gore normalize
  edilmis dusuk cozunurluklu isi haritalarina (K x T x S x S) cizilir ve
  kucuk bir 3B CNN ile siniflandirilir.

Gizlilik (CLAUDE.md Bolum 3-4): girdi yalnizca keypoint koordinatlaridir;
kareye/piksellere erisilmez. Cizilen "goruntu" yalnizca iskelet noktalaridir.

Egitim ve cikarim AYNI fonksiyonlari kullanir (`find_groups`,
`group_region`, `render_volume`, `sample_window`): egitim domaini =
cikarim domaini (CLAUDE.md Bolum 2.1'deki ders).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from safeschool.vision.pose_detector import PersonObservation

NUM_KEYPOINTS = 17
# COCO sol/sag eslesmeleri (yatay ayna artirimi icin)
COCO_FLIP_INDEX = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)

Frames = Sequence[tuple[float, Sequence[PersonObservation]]]


@dataclass(frozen=True)
class VolumeSpec:
    """Hacim geometrisi. Egitim checkpoint'ine yazilir; cikarim ayni degerleri okur."""

    time_steps: int = 16  # pencerede orneklenen kare sayisi
    frame_stride: int = 2  # 15 fps kaynakta 2 -> ~2.1 sn pencere
    size: int = 32  # isi haritasi kenari
    sigma: float = 0.8  # isi haritasi hucresi cinsinden Gauss genisligi
    group_gap: float = 1.6  # iki kisinin ayni grupta sayilmasi icin normalize mesafe
    margin: float = 0.35  # bolge kenar payi (grup kutusunun oranina gore)
    merge_iou: float = 0.2  # pencere icindeki grup bolgelerini birlestirme esigi
    source_fps: float = 15.0  # sistemin isledigi kare hizi (config max_fps)
    min_confidence: float = 0.3

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Region:
    x1: float
    y1: float
    side: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.side / 2.0, self.y1 + self.side / 2.0)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x1 + self.side and self.y1 <= y <= self.y1 + self.side

    def iou(self, other: Region) -> float:
        ix = max(0.0, min(self.x1 + self.side, other.x1 + other.side) - max(self.x1, other.x1))
        iy = max(0.0, min(self.y1 + self.side, other.y1 + other.side) - max(self.y1, other.y1))
        inter = ix * iy
        union = self.side**2 + other.side**2 - inter
        return inter / union if union > 0 else 0.0


def _center(obs: PersonObservation) -> tuple[float, float]:
    b = obs.bbox
    return ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0)


def find_groups(
    observations: Sequence[PersonObservation], max_gap: float, min_people: int = 2
) -> list[list[PersonObservation]]:
    """Bbox merkezleri arasi mesafe / ortalama boy <= max_gap olan kisileri
    birlestirir (union-find). En az `min_people` kisilik gruplari dondurur."""
    n = len(observations)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        ci = _center(observations[i])
        for j in range(i + 1, n):
            cj = _center(observations[j])
            h = max((observations[i].bbox.height + observations[j].bbox.height) / 2.0, 1.0)
            if math.hypot(ci[0] - cj[0], ci[1] - cj[1]) / h <= max_gap:
                parent[root(i)] = root(j)
    groups: dict[int, list[PersonObservation]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(observations[i])
    return [g for g in groups.values() if len(g) >= min_people]


def group_region(group: Sequence[PersonObservation], margin: float) -> Region:
    """Grubun birlesik kutusunu kapsayan, kenar paylı kare bolge."""
    x1 = min(o.bbox.x1 for o in group)
    y1 = min(o.bbox.y1 for o in group)
    x2 = max(o.bbox.x2 for o in group)
    y2 = max(o.bbox.y2 for o in group)
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return Region(cx - side / 2.0, cy - side / 2.0, max(side, 1.0))


def sample_window(
    frames: Frames, end_time: float, spec: VolumeSpec
) -> list[list[PersonObservation]] | None:
    """`end_time` ile biten pencerenin ZAMANA gore orneklenmis kareleri.

    T adim, aralarinda `frame_stride / source_fps` saniye. Her adim en yakin
    kareyi alir (fark adim araliginin yarisindan buyukse bos liste: o anda
    kimse gorunmuyor). Gecmis pencere suresini kapsamiyorsa None.
    `frames` zaman sirali olmali (bos kareler listede olmayabilir)."""
    if not frames:
        return None
    dt = spec.frame_stride / spec.source_fps
    span = (spec.time_steps - 1) * dt
    tol = dt / 2.0
    if frames[0][0] > end_time - span + tol:
        return None
    times = [t for t, _ in frames]
    out: list[list[PersonObservation]] = []
    for k in range(spec.time_steps):
        target = end_time - (spec.time_steps - 1 - k) * dt
        i = bisect.bisect_left(times, target)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(times) and abs(times[j] - target) <= tol and (
                best is None or abs(times[j] - target) < abs(times[best] - target)
            ):
                best = j
        out.append(list(frames[best][1]) if best is not None else [])
    return out


def render_volume(
    window: Sequence[Sequence[PersonObservation]], region: Region, spec: VolumeSpec
) -> np.ndarray:
    """(K, T, S, S) float32 isi haritasi hacmi. Merkezi bolgede olan TUM
    tespitler cizilir (kimlik yok); koordinatlar bolgeye gore normalize."""
    t_steps = len(window)
    size = spec.size
    vol = np.zeros((NUM_KEYPOINTS, t_steps, size, size), dtype=np.float32)
    grid = np.arange(size, dtype=np.float32) + 0.5
    scale = size / region.side
    inv2s2 = 1.0 / (2.0 * spec.sigma**2)
    for t, observations in enumerate(window):
        for obs in observations:
            cx, cy = _center(obs)
            if not region.contains(cx, cy):
                continue
            for k in range(min(NUM_KEYPOINTS, len(obs.keypoints))):
                kp = obs.keypoints[k]
                if kp.confidence < spec.min_confidence:
                    continue
                u = (kp.x - region.x1) * scale
                v = (kp.y - region.y1) * scale
                if not (-2 <= u <= size + 2 and -2 <= v <= size + 2):
                    continue
                gx = np.exp(-((grid - u) ** 2) * inv2s2)
                gy = np.exp(-((grid - v) ** 2) * inv2s2)
                np.maximum(vol[k, t], np.outer(gy, gx) * kp.confidence, out=vol[k, t])
    return vol


def candidate_regions(
    window: Sequence[Sequence[PersonObservation]], spec: VolumeSpec
) -> list[tuple[Region, int]]:
    """Pencerenin orneklenen TUM karelerindeki etkilesim gruplari; ortusen
    bolgeler (IoU >= merge_iou) tek bolgede birlestirilir. Kisiler bir an
    birbirini kapatsa da grup pencerenin baska bir karesinde yakalanir.
    Donus: (bolge, gruptaki en fazla kisi sayisi)."""
    merged: list[tuple[float, float, float, float, int]] = []  # x1, y1, x2, y2, kisi
    for observations in window:
        for g in find_groups(observations, spec.group_gap):
            r = group_region(g, spec.margin)
            box = (r.x1, r.y1, r.x1 + r.side, r.y1 + r.side, len(g))
            for j, m in enumerate(merged):
                mr = Region(m[0], m[1], max(m[2] - m[0], m[3] - m[1]))
                if mr.iou(r) >= spec.merge_iou:
                    merged[j] = (min(m[0], box[0]), min(m[1], box[1]), max(m[2], box[2]),
                                 max(m[3], box[3]), max(m[4], box[4]))
                    break
            else:
                merged.append(box)
    out = []
    for x1, y1, x2, y2, n in merged:
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        out.append((Region(cx - side / 2.0, cy - side / 2.0, side), n))
    return out


def flip_volume(vol: np.ndarray) -> np.ndarray:
    """Yatay ayna: x eksenini ters cevirir, sol/sag keypoint kanallarini takas eder."""
    return vol[list(COCO_FLIP_INDEX), :, :, ::-1].copy()


class SkeletonVolumeNet(nn.Module):
    """Kucuk 3B CNN: (B, K, T, S, S) -> (B,) logit."""

    def __init__(self, in_channels: int = NUM_KEYPOINTS, width: int = 32, dropout: float = 0.3):
        super().__init__()

        def block(c_in: int, c_out: int, stride: tuple[int, int, int]) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm3d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm3d(c_out),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, width, (1, 1, 1)),
            block(width, width * 2, (1, 2, 2)),
            block(width * 2, width * 4, (2, 2, 2)),
            block(width * 4, width * 4, (2, 2, 2)),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x).mean(dim=(2, 3, 4))
        return self.head(f).squeeze(-1)


class VolumeFightClassifier:
    """Egitilmis SkeletonVolumeNet ile bolge bazinda kavga olasiligi."""

    def __init__(
        self, weights: str | Path, device: Literal["auto", "cpu", "cuda"] = "auto"
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        ckpt = torch.load(str(weights), map_location=self._device, weights_only=False)
        self.spec = VolumeSpec(**ckpt["spec"])
        self._model = SkeletonVolumeNet(width=int(ckpt.get("width", 32)))
        self._model.load_state_dict(ckpt["model_state_dict"])
        self._model.to(self._device).eval()
        # Egitimde dev setinde secilen esik (dedektor config'te ezilebilir)
        self.default_threshold = float(ckpt.get("threshold", 0.5))

    def predict(self, volumes: Sequence[np.ndarray]) -> list[float]:
        if not volumes:
            return []
        with torch.no_grad():
            x = torch.from_numpy(np.stack(volumes)).to(self._device)
            return torch.sigmoid(self._model(x)).reshape(-1).tolist()


def frames_from_tracks(tracks: Any) -> list[tuple[float, list[PersonObservation]]]:
    """TrackBuffer gecmislerinden zaman sirali kare listesi kurar.

    Cikarimda dedektor bunu kullanir; egitimde ayni TrackBuffer tekrar
    oynatilip `smoothed_frames` ile ayni icerik elde edilir. Bos kareler
    (hic kisi yok) listede yer almaz, iki tarafta da ayni sekilde."""
    by_time: dict[float, list[PersonObservation]] = {}
    for history in tracks.values():
        for obs in history.observations:
            by_time.setdefault(obs.timestamp, []).append(obs)
    return [(t, by_time[t]) for t in sorted(by_time)]


def smoothed_frames(
    frames: Frames,
    *,
    smooth_keypoints: bool,
    min_cutoff: float,
    beta: float,
    min_confidence: float,
) -> list[tuple[float, list[PersonObservation]]]:
    """Ham takip ciktisini cikarimdaki TrackBuffer ile ayni sekilde yumusatir
    (egitim verisi icin). Sonuc `frames_from_tracks` ile aynidir."""
    from safeschool.analysis.track_buffer import TrackBuffer

    buffer = TrackBuffer(
        window_seconds=1e9,
        smooth_keypoints=smooth_keypoints,
        min_cutoff=min_cutoff,
        beta=beta,
        min_confidence=min_confidence,
    )
    for now, observations in frames:
        buffer.update(observations, now=now)
    return frames_from_tracks(buffer.active_tracks())
