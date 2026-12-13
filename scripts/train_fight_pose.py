"""Cikarilmis anonim iskelet dizileri (.npz) uzerinde hafif 1D-CNN + GRU
FIGHT dogrulama modelini egitir ve agirliklari `.pt` olarak kaydeder.
"""

from __future__ import annotations

import argparse
import copy
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from safeschool.analysis.pose_fight_classifier import (
    DEFAULT_SEQ_LEN,
    PoseFightNet,
    augment_pair_features,
    extract_pair_features,
    save_fight_pose_checkpoint,
)
from safeschool.logging_setup import setup_logging
from safeschool.vision.pose_detector import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    PersonObservation,
)
from scripts.make_synthetic import _pose_keypoints, calm_pair_sequence, fight_sequence

logger = logging.getLogger(__name__)


class PoseSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self._x = features.astype(np.float32)
        self._y = labels.astype(np.float32)
        self._augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self._x[idx]
        if self._augment:
            seq = augment_pair_features(seq, self._rng)
        return torch.from_numpy(seq.copy()), torch.tensor(self._y[idx], dtype=torch.float32)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    video_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    """Pencere veya video seviyesinde precision, recall, F1 ve accuracy hesaplar."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)

    if video_ids is not None and len(video_ids) == len(yt) and len(yt) > 0:
        grouped_true: dict[str, int] = {}
        grouped_prob: dict[str, float] = {}
        for vid, label, prob in zip(video_ids, yt, yp, strict=True):
            key = str(vid)
            grouped_true[key] = max(grouped_true.get(key, 0), int(label))
            grouped_prob[key] = max(grouped_prob.get(key, 0.0), float(prob))
        keys = sorted(grouped_true)
        yt = np.array([grouped_true[k] for k in keys], dtype=np.int64)
        yp = np.array([grouped_prob[k] for k in keys], dtype=np.float64)

    pred = (yp >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(yt) if len(yt) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def _resolve_device(device: Literal["auto", "cpu", "cuda"]) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    output_path: str | Path,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    seq_len: int = DEFAULT_SEQ_LEN,
    min_confidence: float = 0.3,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    seed: int = 42,
    augment: bool = True,
    val_video_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    """PoseFightNet modelini egitir, en iyi val F1 agirliklarini kaydeder."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch_device = _resolve_device(device)
    feature_dim = int(x_train.shape[2])

    train_ds = PoseSequenceDataset(x_train, y_train, augment=augment, seed=seed)
    val_ds = PoseSequenceDataset(x_val, y_val, augment=False, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False)

    model = PoseFightNet(feature_dim=feature_dim, hidden_dim=hidden_dim).to(torch_device)
    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=torch_device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: dict[str, float] = {}

    for _epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(torch_device)
            yb = yb.to(torch_device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        probs: list[np.ndarray] = []
        with torch.inference_mode():
            for xb, _ in val_loader:
                logits = model(xb.to(torch_device))
                probs.append(torch.sigmoid(logits).cpu().numpy())

        y_prob = np.concatenate(probs) if probs else np.zeros((0,), dtype=np.float32)
        metrics = compute_binary_metrics(y_val, y_prob, threshold=0.5, video_ids=val_video_ids)
        if metrics["f1"] >= best_f1:
            best_f1 = metrics["f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = metrics

    model.load_state_dict(best_state)
    save_fight_pose_checkpoint(
        output_path,
        model,
        seq_len=seq_len,
        min_confidence=min_confidence,
        threshold=0.5,
        metrics=best_metrics,
    )
    return best_metrics


def _waving_pair(
    duration_s: float = 2.0, fps: float = 15.0, height: float = 200.0
) -> dict[int, list[PersonObservation]]:
    dt = 1.0 / fps
    n_frames = int(duration_s * fps)
    seq_a: list[PersonObservation] = []
    seq_b: list[PersonObservation] = []
    for i in range(n_frames):
        t = i * dt
        kp_a = _pose_keypoints("standing", 200.0, 300.0, height)
        dy = -0.3 * height if i % 2 == 0 else 0.3 * height
        kp_a["left_wrist"] = (170.0, 140.0 + dy, 0.9)
        seq_a.append(
            PersonObservation(
                track_id=1,
                bbox=BoundingBox(160.0, 100.0, 225.0, 300.0),
                keypoints=tuple(Keypoint(*kp_a[name]) for name in COCO_KEYPOINT_NAMES),
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )
        kp_b = _pose_keypoints("standing", 310.0, 300.0, height)
        seq_b.append(
            PersonObservation(
                track_id=2,
                bbox=BoundingBox(285.0, 100.0, 335.0, 300.0),
                keypoints=tuple(Keypoint(*kp_b[name]) for name in COCO_KEYPOINT_NAMES),
                score=0.9,
                timestamp=t,
                frame_index=i,
                frame_width=640,
                frame_height=480,
            )
        )
    return {1: seq_a, 2: seq_b}


def _build_synthetic_dataset(
    seq_len: int = DEFAULT_SEQ_LEN, n_per_class: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for i in range(n_per_class):
        amp = float(rng.uniform(0.25, 0.45))
        sep = float(rng.uniform(0.12, 0.4))
        fight = fight_sequence(duration_s=2.0, fps=15.0, separation=sep, wrist_amplitude=amp)
        xs.append(extract_pair_features(fight[1], fight[2], seq_len=seq_len))
        ys.append(1)

        if i % 2 == 0:
            neg = calm_pair_sequence(duration_s=2.0, fps=15.0, separation=sep)
        else:
            neg = _waving_pair(duration_s=2.0, fps=15.0)
        xs.append(extract_pair_features(neg[1], neg[2], seq_len=seq_len))
        ys.append(0)

    x_arr = np.stack(xs).astype(np.float32)
    y_arr = np.array(ys, dtype=np.int64)
    split = int(0.75 * len(x_arr))
    return x_arr[:split], y_arr[:split], x_arr[split:], y_arr[split:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PoseFightNet (1D-CNN+GRU) iskelet dizisi kavga siniflandiricisini egitir."
    )
    parser.add_argument("--data", default=None, help="extract_fight_poses.py ciktisi .npz dosyasi")
    parser.add_argument("--output", default="runs/fight_pose/best.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Sentetik veriyle hizli mekanizma dogrulama egitimi yapar.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    if args.synthetic_smoke:
        x_tr, y_tr, x_va, y_va = _build_synthetic_dataset()
        val_vids = None
    elif args.data is not None:
        npz = np.load(args.data, allow_pickle=False)
        x_tr, y_tr = npz["X_train"], npz["y_train"]
        x_va, y_va = npz["X_val"], npz["y_val"]
        val_vids = list(npz["video_ids_val"]) if "video_ids_val" in npz else None
    else:
        raise SystemExit("--data <npz> veya --synthetic-smoke parametresi gereklidir")

    metrics = train_model(
        x_tr,
        y_tr,
        x_va,
        y_va,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        device=args.device,
        seed=args.seed,
        val_video_ids=val_vids,
    )
    logger.info(
        "Egitim bitti -> %s | P=%.3f R=%.3f F1=%.3f Acc=%.3f",
        args.output,
        metrics.get("precision", 0.0),
        metrics.get("recall", 0.0),
        metrics.get("f1", 0.0),
        metrics.get("accuracy", 0.0),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
