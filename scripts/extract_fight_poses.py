"""Etiketli video klasorlerinden (orn. RWF-2000: Fight / NonFight) yalnizca
anonim iskelet dizileri (piksel/yuz olmadan `(N, T, 176)` `.npz`) cikarir.

Hem `train/Fight`, `train/NonFight`, `val/Fight`, `val/NonFight` alt dizin
yapisini hem de duz `Fight/`, `NonFight/` yapisini (deterministik bolme ile)
destekler.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from safeschool.analysis.geometry import keypoint_midpoint
from safeschool.analysis.pose_fight_classifier import (
    DEFAULT_SEQ_LEN,
    FEATURE_DIM,
    extract_pair_features,
)
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.logging_setup import setup_logging
from safeschool.vision.pose_detector import PersonObservation
from safeschool.vision.tracker import PoseTracker

logger = logging.getLogger(__name__)
_VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".webm"}


def _pair_distance(obs_a: PersonObservation, obs_b: PersonObservation, min_conf: float) -> float:
    ha = keypoint_midpoint(obs_a, "left_hip", "right_hip", min_conf, allow_single=True)
    hb = keypoint_midpoint(obs_b, "left_hip", "right_hip", min_conf, allow_single=True)
    ca = (
        ha
        if ha is not None
        else ((obs_a.bbox.x1 + obs_a.bbox.x2) / 2, (obs_a.bbox.y1 + obs_a.bbox.y2) / 2)
    )
    cb = (
        hb
        if hb is not None
        else ((obs_b.bbox.x1 + obs_b.bbox.x2) / 2, (obs_b.bbox.y1 + obs_b.bbox.y2) / 2)
    )
    avg_h = max((obs_a.bbox.height + obs_b.bbox.height) / 2.0, 1.0)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / avg_h


def _mean_pair_distance(
    seq_a: Sequence[PersonObservation], seq_b: Sequence[PersonObservation], min_conf: float
) -> float | None:
    dists: list[float] = []
    for a in seq_a:
        b = min(seq_b, key=lambda o: abs(o.timestamp - a.timestamp))
        if abs(b.timestamp - a.timestamp) <= 0.2:
            dists.append(_pair_distance(a, b, min_conf))
    if len(dists) < max(3, min(len(seq_a), len(seq_b)) // 3):
        return None
    return sum(dists) / len(dists)


def extract_windows_from_tracks(
    tracks_by_id: Mapping[int, Sequence[PersonObservation]],
    seq_len: int = DEFAULT_SEQ_LEN,
    stride: int = 12,
    min_confidence: float = 0.3,
    max_proximity: float = 2.0,
) -> list[np.ndarray]:
    """Track sozlugunden zaman pencereleri icinde en yakin kisi ciftinin
    `(seq_len, FEATURE_DIM)` ozellik matrislerini cikarir."""
    if len(tracks_by_id) < 2:
        return []

    all_times = sorted({o.timestamp for seq in tracks_by_id.values() for o in seq})
    if len(all_times) < 2:
        return []

    windows: list[np.ndarray] = []
    step = max(1, stride)
    end_indices = (
        [len(all_times) - 1]
        if len(all_times) <= seq_len
        else list(range(seq_len - 1, len(all_times), step))
    )
    if end_indices[-1] != len(all_times) - 1 and len(all_times) > seq_len:
        end_indices.append(len(all_times) - 1)

    for end_idx in end_indices:
        start_idx = max(0, end_idx - seq_len + 1)
        t_start = all_times[start_idx]
        t_end = all_times[end_idx]

        sliced: dict[int, list[PersonObservation]] = {}
        for tid, seq in tracks_by_id.items():
            sub = [o for o in seq if t_start - 1e-6 <= o.timestamp <= t_end + 1e-6]
            if len(sub) >= 2:
                sliced[tid] = sub

        if len(sliced) < 2:
            continue

        best_pair: tuple[int, int] | None = None
        best_dist = max_proximity
        for id_a, id_b in combinations(sliced, 2):
            dist = _mean_pair_distance(sliced[id_a], sliced[id_b], min_confidence)
            if dist is not None and dist <= best_dist:
                best_dist = dist
                best_pair = (id_a, id_b)

        if best_pair is None:
            continue

        feats = extract_pair_features(
            sliced[best_pair[0]],
            sliced[best_pair[1]],
            seq_len=seq_len,
            min_confidence=min_confidence,
        )
        windows.append(feats)

    return windows


def extract_video_sequences(
    video_path: Path,
    weights: str = "yolo11n-pose.pt",
    conf: float = 0.4,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    target_fps: float = 15.0,
    seq_len: int = DEFAULT_SEQ_LEN,
    stride: int = 12,
    min_confidence: float = 0.3,
    max_proximity: float = 2.0,
) -> list[np.ndarray]:
    """Tek bir videodan ByteTrack + One-Euro yumusatma ile ikili iskelet dizileri cikarir."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Video acilamadi: %s", video_path)
        return []

    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    frame_step = max(1, round(src_fps / target_fps)) if target_fps > 0 else 1

    tracker = PoseTracker(weights=weights, conf=conf, device=device)
    buffer = TrackBuffer(window_seconds=max(10.0, (seq_len / max(target_fps, 1.0)) * 2.0))
    tracks_history: dict[int, list[PersonObservation]] = {}

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                timestamp = frame_idx / max(src_fps, 1.0)
                obs_list = tracker.track(frame, timestamp=timestamp, frame_index=frame_idx)
                buffer.update(obs_list, now=timestamp)
                for tid, hist in buffer.active_tracks().items():
                    if hist.last.frame_index == frame_idx:
                        tracks_history.setdefault(tid, []).append(hist.last)
            frame_idx += 1
    finally:
        cap.release()

    return extract_windows_from_tracks(
        tracks_history,
        seq_len=seq_len,
        stride=stride,
        min_confidence=min_confidence,
        max_proximity=max_proximity,
    )


def _list_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES
    )


def _discover_dataset(
    dataset_root: Path, val_ratio: float, seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    train_fight = _list_videos(dataset_root / "train" / "Fight")
    train_non = _list_videos(dataset_root / "train" / "NonFight")
    val_fight = _list_videos(dataset_root / "val" / "Fight")
    val_non = _list_videos(dataset_root / "val" / "NonFight")

    if train_fight or train_non:
        train_items = [(p, 1) for p in train_fight] + [(p, 0) for p in train_non]
        val_items = [(p, 1) for p in val_fight] + [(p, 0) for p in val_non]
        return train_items, val_items

    all_items = [(p, 1) for p in _list_videos(dataset_root / "Fight")] + [
        (p, 0) for p in _list_videos(dataset_root / "NonFight")
    ]
    if not all_items:
        raise FileNotFoundError(
            f"{dataset_root} icinde Fight/NonFight veya train/val alt klasorleri bulunamadi"
        )

    rng = random.Random(seed)
    rng.shuffle(all_items)
    n_val = max(1, round(len(all_items) * val_ratio))
    return all_items[n_val:], all_items[:n_val]


def _encode_split(
    items: Sequence[tuple[Path, int]],
    *,
    weights: str,
    conf: float,
    device: Literal["auto", "cpu", "cuda"],
    target_fps: float,
    seq_len: int,
    stride: int,
    min_confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    vids: list[str] = []

    for i, (video_path, label) in enumerate(items, 1):
        windows = extract_video_sequences(
            video_path,
            weights=weights,
            conf=conf,
            device=device,
            target_fps=target_fps,
            seq_len=seq_len,
            stride=stride,
            min_confidence=min_confidence,
        )
        for win in windows:
            xs.append(win)
            ys.append(label)
            vids.append(video_path.stem)
        if i % 50 == 0 or i == len(items):
            logger.info("%d/%d video islendi (%d pencere)", i, len(items), len(xs))

    if not xs:
        return (
            np.zeros((0, seq_len, FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=object),
        )
    return (
        np.stack(xs).astype(np.float32),
        np.array(ys, dtype=np.int64),
        np.array(vids, dtype=str),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Videolardan anonim iskelet dizileri cikarip .npz olarak kaydeder."
    )
    parser.add_argument("--dataset-dir", required=True, help="RWF-2000 vb. kok klasor")
    parser.add_argument("--output", default="outputs/fight_poses.npz")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--min-conf", type=float, default=0.3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    train_items, val_items = _discover_dataset(Path(args.dataset_dir), args.val_ratio, args.seed)
    logger.info("Kesfedilen videolar -> train=%d, val=%d", len(train_items), len(val_items))

    x_tr, y_tr, v_tr = _encode_split(
        train_items,
        weights=args.pose_weights,
        conf=args.conf,
        device=args.device,
        target_fps=args.fps,
        seq_len=args.seq_len,
        stride=args.stride,
        min_confidence=args.min_conf,
    )
    x_va, y_va, v_va = _encode_split(
        val_items,
        weights=args.pose_weights,
        conf=args.conf,
        device=args.device,
        target_fps=args.fps,
        seq_len=args.seq_len,
        stride=args.stride,
        min_confidence=args.min_conf,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X_train=x_tr,
        y_train=y_tr,
        video_ids_train=v_tr,
        X_val=x_va,
        y_val=y_va,
        video_ids_val=v_va,
    )
    logger.info("Kaydedildi: %s (X_train=%s, X_val=%s)", out_path, x_tr.shape, x_va.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
