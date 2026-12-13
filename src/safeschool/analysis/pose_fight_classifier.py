"""Gizlilik odakli iskelet dizisi tabanli kavga (FIGHT) dogrulayicisi.

Yalnizca `PersonObservation` keypoint ve bbox geometrisi uzerinde calisir;
ham kare piksellerine veya yuzlere kesinlikle erismez (`CLAUDE.md` Bolum 3-4).
Iki kisinin normalize iskelet dizisini (konum + hiz + ikili etkilesim
ozellikleri) hafif bir 1D-CNN + cift yonlu GRU agi ile siniflandirir.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
import torch.nn as nn

from safeschool.analysis.geometry import Point, bbox_iou, keypoint_midpoint
from safeschool.vision.pose_detector import PersonObservation

NUM_KEYPOINTS = 17
DEFAULT_SEQ_LEN = 24
PAIR_SCALAR_DIM = 6
_POS_BLOCK_SIZE = NUM_KEYPOINTS * 3  # 51 (x, y, conf)
_VEL_BLOCK_SIZE = NUM_KEYPOINTS * 2  # 34 (vx, vy)
FEATURE_DIM = _POS_BLOCK_SIZE * 2 + _VEL_BLOCK_SIZE * 2 + PAIR_SCALAR_DIM  # 176

_COCO_LR_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)
_LEFT_WRIST_IDX = 9
_RIGHT_WRIST_IDX = 10
_MAX_NORM_SPEED = 15.0


class PoseFightVerifierProtocol(Protocol):
    def predict_fight_probability(
        self,
        obs_a: Sequence[PersonObservation],
        obs_b: Sequence[PersonObservation],
    ) -> float: ...


def _hip_center(obs: PersonObservation, min_confidence: float) -> Point:
    hip = keypoint_midpoint(obs, "left_hip", "right_hip", min_confidence, allow_single=True)
    if hip is not None:
        return hip
    return ((obs.bbox.x1 + obs.bbox.x2) / 2.0, (obs.bbox.y1 + obs.bbox.y2) / 2.0)


def _shoulder_center(obs: PersonObservation, min_confidence: float) -> Point:
    sh = keypoint_midpoint(
        obs, "left_shoulder", "right_shoulder", min_confidence, allow_single=True
    )
    if sh is not None:
        return sh
    return _hip_center(obs, min_confidence)


def _torso_center(obs: PersonObservation, min_confidence: float) -> Point:
    sh = _shoulder_center(obs, min_confidence)
    hip = _hip_center(obs, min_confidence)
    return ((sh[0] + hip[0]) / 2.0, (sh[1] + hip[1]) / 2.0)


def _closest_by_time(
    observations: Sequence[PersonObservation], target_time: float
) -> PersonObservation:
    return min(observations, key=lambda o: abs(o.timestamp - target_time))


def _normalized_kps(
    obs: PersonObservation, origin: Point, scale: float, min_confidence: float
) -> tuple[np.ndarray, np.ndarray]:
    """(17, 2) normalize (x, y) dizisi ile (17,) guven dizisi dondurur."""
    coords = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    confs = np.zeros(NUM_KEYPOINTS, dtype=np.float32)
    ox, oy = origin
    n = min(len(obs.keypoints), NUM_KEYPOINTS)
    for k in range(n):
        kp = obs.keypoints[k]
        if kp.confidence >= min_confidence:
            coords[k, 0] = (kp.x - ox) / scale
            coords[k, 1] = (kp.y - oy) / scale
            confs[k] = kp.confidence
    return coords, confs


def _min_wrist_distance(
    actor: PersonObservation,
    target_torso: Point,
    scale: float,
    min_confidence: float,
    fallback: float,
) -> float:
    tx, ty = target_torso
    dists: list[float] = []
    for idx in (_LEFT_WRIST_IDX, _RIGHT_WRIST_IDX):
        if idx < len(actor.keypoints):
            kp = actor.keypoints[idx]
            if kp.confidence >= min_confidence:
                dists.append(math.hypot(kp.x - tx, kp.y - ty) / scale)
    return min(dists) if dists else fallback


def extract_pair_features(
    obs_a: Sequence[PersonObservation],
    obs_b: Sequence[PersonObservation],
    seq_len: int = DEFAULT_SEQ_LEN,
    min_confidence: float = 0.3,
) -> np.ndarray:
    """Iki kisi dizisinden olcek/konum degismez `(seq_len, FEATURE_DIM)` tensor cikarir."""
    out = np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    if not obs_a or not obs_b:
        return out

    indices = np.round(np.linspace(0, len(obs_a) - 1, seq_len)).astype(int)
    pairs = [(obs_a[i], _closest_by_time(obs_b, obs_a[i].timestamp)) for i in indices]

    mean_height = sum((a.bbox.height + b.bbox.height) / 2.0 for a, b in pairs) / len(pairs)
    scale = max(mean_height, 1.0)

    prev_coords_a: np.ndarray | None = None
    prev_coords_b: np.ndarray | None = None
    prev_confs_a: np.ndarray | None = None
    prev_confs_b: np.ndarray | None = None
    prev_hip_dist = 0.0
    prev_t: float | None = None

    for t_idx, (a_t, b_t) in enumerate(pairs):
        hip_a = _hip_center(a_t, min_confidence)
        hip_b = _hip_center(b_t, min_confidence)
        sh_a = _shoulder_center(a_t, min_confidence)
        sh_b = _shoulder_center(b_t, min_confidence)
        torso_a = ((sh_a[0] + hip_a[0]) / 2.0, (sh_a[1] + hip_a[1]) / 2.0)
        torso_b = ((sh_b[0] + hip_b[0]) / 2.0, (sh_b[1] + hip_b[1]) / 2.0)

        origin = ((hip_a[0] + hip_b[0]) / 2.0, (hip_a[1] + hip_b[1]) / 2.0)
        coords_a, confs_a = _normalized_kps(a_t, origin, scale, min_confidence)
        coords_b, confs_b = _normalized_kps(b_t, origin, scale, min_confidence)

        pos_a = np.column_stack([coords_a, confs_a]).reshape(-1)
        pos_b = np.column_stack([coords_b, confs_b]).reshape(-1)

        vel_a = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
        vel_b = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)

        hip_dist = math.hypot(hip_a[0] - hip_b[0], hip_a[1] - hip_b[1]) / scale
        sh_dist = math.hypot(sh_a[0] - sh_b[0], sh_a[1] - sh_b[1]) / scale
        wrist_a_to_b = _min_wrist_distance(a_t, torso_b, scale, min_confidence, hip_dist)
        wrist_b_to_a = _min_wrist_distance(b_t, torso_a, scale, min_confidence, hip_dist)
        iou = bbox_iou(a_t.bbox, b_t.bbox)

        approach_speed = 0.0
        dt = (a_t.timestamp - prev_t) if prev_t is not None else 0.0
        if (
            t_idx > 0
            and dt > 1e-6
            and prev_coords_a is not None
            and prev_coords_b is not None
            and prev_confs_a is not None
            and prev_confs_b is not None
        ):
            valid_a = (confs_a >= min_confidence) & (prev_confs_a >= min_confidence)
            valid_b = (confs_b >= min_confidence) & (prev_confs_b >= min_confidence)
            vel_a[valid_a] = np.clip(
                (coords_a[valid_a] - prev_coords_a[valid_a]) / dt,
                -_MAX_NORM_SPEED,
                _MAX_NORM_SPEED,
            )
            vel_b[valid_b] = np.clip(
                (coords_b[valid_b] - prev_coords_b[valid_b]) / dt,
                -_MAX_NORM_SPEED,
                _MAX_NORM_SPEED,
            )
            approach_speed = float(
                np.clip(-(hip_dist - prev_hip_dist) / dt, -_MAX_NORM_SPEED, _MAX_NORM_SPEED)
            )

        offset = 0
        out[t_idx, offset : offset + _POS_BLOCK_SIZE] = pos_a
        offset += _POS_BLOCK_SIZE
        out[t_idx, offset : offset + _POS_BLOCK_SIZE] = pos_b
        offset += _POS_BLOCK_SIZE
        out[t_idx, offset : offset + _VEL_BLOCK_SIZE] = vel_a.reshape(-1)
        offset += _VEL_BLOCK_SIZE
        out[t_idx, offset : offset + _VEL_BLOCK_SIZE] = vel_b.reshape(-1)
        offset += _VEL_BLOCK_SIZE
        out[t_idx, offset : offset + PAIR_SCALAR_DIM] = np.array(
            [hip_dist, sh_dist, wrist_a_to_b, wrist_b_to_a, iou, approach_speed],
            dtype=np.float32,
        )

        prev_coords_a = coords_a
        prev_coords_b = coords_b
        prev_confs_a = confs_a
        prev_confs_b = confs_b
        prev_hip_dist = hip_dist
        prev_t = a_t.timestamp

    return out


def flip_pair_features(seq: np.ndarray) -> np.ndarray:
    """Yatay ayna cevirme: x ve vx isaretini ters cevirir, COCO sol/sag indekslerini takas eder."""
    flipped = seq.copy()

    for start in (0, _POS_BLOCK_SIZE):
        block = flipped[:, start : start + _POS_BLOCK_SIZE].reshape(
            -1, NUM_KEYPOINTS, 3
        )
        block[:, :, 0] *= -1.0
        for left_i, right_i in _COCO_LR_PAIRS:
            tmp = block[:, left_i, :].copy()
            block[:, left_i, :] = block[:, right_i, :]
            block[:, right_i, :] = tmp

    vel_start = _POS_BLOCK_SIZE * 2
    for start in (vel_start, vel_start + _VEL_BLOCK_SIZE):
        block = flipped[:, start : start + _VEL_BLOCK_SIZE].reshape(
            -1, NUM_KEYPOINTS, 2
        )
        block[:, :, 0] *= -1.0
        for left_i, right_i in _COCO_LR_PAIRS:
            tmp = block[:, left_i, :].copy()
            block[:, left_i, :] = block[:, right_i, :]
            block[:, right_i, :] = tmp

    return flipped


def swap_pair_features(seq: np.ndarray) -> np.ndarray:
    """Iki kisinin rollerini takas eder (A <-> B) ve bilek-hedef mesafe skalerlerini degistirir."""
    swapped = seq.copy()

    pos_a = swapped[:, 0:_POS_BLOCK_SIZE].copy()
    swapped[:, 0:_POS_BLOCK_SIZE] = swapped[:, _POS_BLOCK_SIZE : _POS_BLOCK_SIZE * 2]
    swapped[:, _POS_BLOCK_SIZE : _POS_BLOCK_SIZE * 2] = pos_a

    vel_start = _POS_BLOCK_SIZE * 2
    vel_a = swapped[:, vel_start : vel_start + _VEL_BLOCK_SIZE].copy()
    swapped[:, vel_start : vel_start + _VEL_BLOCK_SIZE] = swapped[
        :, vel_start + _VEL_BLOCK_SIZE : vel_start + _VEL_BLOCK_SIZE * 2
    ]
    swapped[:, vel_start + _VEL_BLOCK_SIZE : vel_start + _VEL_BLOCK_SIZE * 2] = vel_a

    scalar_start = vel_start + _VEL_BLOCK_SIZE * 2
    tmp_w = swapped[:, scalar_start + 2].copy()
    swapped[:, scalar_start + 2] = swapped[:, scalar_start + 3]
    swapped[:, scalar_start + 3] = tmp_w
    return swapped


def augment_pair_features(
    seq: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.015,
    drop_prob: float = 0.05,
) -> np.ndarray:
    """Egitim sirasinda rastgele ayna/rol takasi, gurultu ve keypoint dusurme uygular."""
    aug = seq.copy()
    if rng.random() < 0.5:
        aug = flip_pair_features(aug)
    if rng.random() < 0.5:
        aug = swap_pair_features(aug)

    t_steps = aug.shape[0]
    vel_start = _POS_BLOCK_SIZE * 2
    for person_idx, pos_start in enumerate((0, _POS_BLOCK_SIZE)):
        pos = aug[:, pos_start : pos_start + _POS_BLOCK_SIZE].reshape(
            t_steps, NUM_KEYPOINTS, 3
        )
        vel_offset = vel_start + person_idx * _VEL_BLOCK_SIZE
        vel = aug[:, vel_offset : vel_offset + _VEL_BLOCK_SIZE].reshape(
            t_steps, NUM_KEYPOINTS, 2
        )
        active = pos[:, :, 2] > 0.0
        if noise_std > 0.0 and np.any(active):
            noise = rng.normal(0.0, noise_std, size=(t_steps, NUM_KEYPOINTS, 2)).astype(
                np.float32
            )
            pos[:, :, :2][active] += noise[active]
        if drop_prob > 0.0:
            drop_mask = rng.random(size=(t_steps, NUM_KEYPOINTS)) < drop_prob
            pos[drop_mask] = 0.0
            vel[drop_mask] = 0.0

    return aug


class PoseFightNet(nn.Module):
    """Hafif 1D-CNN + cift yonlu GRU iskelet dizisi siniflandiricisi."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        self.input_norm = nn.LayerNorm(feature_dim)
        self.conv1 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(x).transpose(1, 2)  # (B, F, T)
        h = self.dropout(self.act(self.conv1(h)))
        h = self.dropout(self.act(self.conv2(h)))
        h = h.transpose(1, 2)  # (B, T, H)
        gru_out, _ = self.gru(h)
        mean_pool = gru_out.mean(dim=1)
        max_pool = gru_out.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(pooled).squeeze(-1)


def save_fight_pose_checkpoint(
    path: str | Path,
    model: PoseFightNet,
    *,
    seq_len: int,
    min_confidence: float,
    threshold: float = 0.5,
    metrics: dict[str, float] | None = None,
) -> None:
    """`torch.load(..., weights_only=True)` ile guvenle yuklenebilir agirlik kaydi."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_metrics = {str(k): float(v) for k, v in (metrics or {}).items()}
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "feature_dim": int(model.feature_dim),
        "hidden_dim": int(model.hidden_dim),
        "seq_len": int(seq_len),
        "min_confidence": float(min_confidence),
        "threshold": float(threshold),
        "metrics": clean_metrics,
    }
    torch.save(payload, out_path)


def _resolve_device(device: Literal["auto", "cpu", "cuda"]) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TorchPoseFightVerifier:
    """Egitilmis `PoseFightNet` agirliklariyla FIGHT olasılıgi uretir."""

    def __init__(
        self,
        weights: str | Path,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        min_confidence: float | None = None,
    ) -> None:
        self._device = _resolve_device(device)
        ckpt = torch.load(Path(weights), map_location=self._device, weights_only=True)
        self._seq_len = int(ckpt["seq_len"])
        self._min_confidence = (
            float(min_confidence)
            if min_confidence is not None
            else float(ckpt.get("min_confidence", 0.3))
        )
        self.default_threshold = float(ckpt.get("threshold", 0.5))

        self._model = PoseFightNet(
            feature_dim=int(ckpt.get("feature_dim", FEATURE_DIM)),
            hidden_dim=int(ckpt.get("hidden_dim", 64)),
        )
        self._model.load_state_dict(ckpt["model_state_dict"])
        self._model.to(self._device)
        self._model.eval()

    def predict_fight_probability(
        self,
        obs_a: Sequence[PersonObservation],
        obs_b: Sequence[PersonObservation],
    ) -> float:
        features = extract_pair_features(
            obs_a,
            obs_b,
            seq_len=self._seq_len,
            min_confidence=self._min_confidence,
        )
        tensor = torch.from_numpy(features).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            logit = self._model(tensor)
            prob = torch.sigmoid(logit).item()
        return float(prob)
