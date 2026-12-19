"""Grup merkezli iskelet hacmi kavga modelini (SkeletonVolumeNet) egitir.

Girdi: `evaluate_fight_videos.py --save-tracks` ile kaydedilmis ham takip
onbellegi (RWF-2000 train). Takip ciktisi, cikarimdaki TrackBuffer ile ayni
ayarlarla yumusatilir; pencere/grup/cizim `safeschool.analysis.fight_volume`
fonksiyonlariyla yapilir (egitim domaini = cikarim domaini).

Etiket video duzeyindedir; bir pencerede birden fazla grup olabilir. Coklu
ornek ogrenme (MIL): pencerenin skoru gruplarinin EN YUKSEK logit'idir.

Model secimi ve esik: train'in videolarinin bir kismi (`--dev-ratio`) ayri
tutulur. Epoch secimi ve esik bu dev setinde yapilir; RWF val (test) egitim
boyunca hic gorulmez.

Ornek:
    python scripts/train_fight_volume.py --tracks data/processed/rwf_train_tracks.pkl \\
        --output runs/fight_volume/best.pt --device cuda
"""

from __future__ import annotations

import argparse
import copy
import logging
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from safeschool.analysis.fight_volume import (
    Region,
    SkeletonVolumeNet,
    VolumeSpec,
    candidate_regions,
    flip_volume,
    render_volume,
    sample_window,
    smoothed_frames,
)
from safeschool.config import load_config
from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

Sample = tuple[int, float]  # (video indeksi, pencere sonu zamani sn)


def end_times(frames: list, spec: VolumeSpec, stride_frames: int, clip_end: float) -> list[float]:
    """Klip boyunca pencere sonu zamanlari (klip 0. saniyede baslar)."""
    dt = stride_frames / spec.source_fps
    first = (spec.time_steps - 1) * spec.frame_stride / spec.source_fps
    n = int((clip_end - first) / dt + 1e-9) + 1
    return [round(first + i * dt, 4) for i in range(max(n, 0))]


def build_samples(
    videos: list[list], clip_ends: list[float], spec: VolumeSpec, sample_stride: int
) -> list[Sample]:
    out: list[Sample] = []
    for vi, frames in enumerate(videos):
        for end in end_times(frames, spec, sample_stride, clip_ends[vi]):
            window = sample_window(frames, end, spec)
            if window is not None and candidate_regions(window, spec):
                out.append((vi, end))
    return out


def jitter(region: Region, rng: random.Random, amount: float) -> Region:
    side = region.side * rng.uniform(1 - amount, 1 + amount)
    cx, cy = region.center
    cx += rng.uniform(-amount, amount) * region.side
    cy += rng.uniform(-amount, amount) * region.side
    return Region(cx - side / 2, cy - side / 2, side)


def make_bag(
    frames: list, end: float, spec: VolumeSpec, max_groups: int,
    rng: random.Random | None,
) -> list[np.ndarray]:
    window = sample_window(frames, end, spec)
    if window is None:
        return []
    regions = candidate_regions(window, spec)
    regions.sort(key=lambda r: -r[1])
    vols = []
    for region, _ in regions[:max_groups]:
        if rng is not None:
            region = jitter(region, rng, 0.1)
        vol = render_volume(window, region, spec)
        if rng is not None:
            if rng.random() < 0.5:
                vol = flip_volume(vol)
            if rng.random() < 0.5:  # anahtar nokta kanali dusurme
                drop = rng.sample(range(vol.shape[0]), k=rng.randint(1, 3))
                vol[drop] = 0.0
        vols.append(vol)
    return vols


def batch_logits(
    model: nn.Module, bags: list[list[np.ndarray]], device: torch.device
) -> torch.Tensor:
    flat = [v for bag in bags for v in bag]
    x = torch.from_numpy(np.stack(flat)).to(device)
    logits = model(x)
    out, pos = [], 0
    for bag in bags:
        out.append(logits[pos : pos + len(bag)].max())
        pos += len(bag)
    return torch.stack(out)


def video_scores(
    probs_by_video: dict[int, list[tuple[float, float]]], confirm_k: int, confirm_n: int
) -> dict[int, float]:
    """Dedektorun zamansal kuralinin ozeti: ardisik `confirm_n` pencerede
    k'inci en yuksek olasiligin maksimumu (alarm icin k pencere esigi gecmeli)."""
    out: dict[int, float] = {}
    for vi, items in probs_by_video.items():
        p = [prob for _, prob in sorted(items)]
        best = 0.0
        for s in range(len(p)):
            chunk = sorted(p[s : s + confirm_n], reverse=True)
            if len(chunk) >= confirm_k:
                best = max(best, chunk[confirm_k - 1])
        out[vi] = best
    return out


def auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(
    model: nn.Module, videos: list[list], clip_ends: list[float], labels: list[int],
    vids: list[int], spec: VolumeSpec, eval_stride: int, max_groups: int, confirm_k: int,
    confirm_n: int, device: torch.device,
) -> tuple[dict[int, float], list[int]]:
    model.eval()
    probs: dict[int, list[tuple[float, float]]] = {vi: [] for vi in vids}
    with torch.no_grad():
        for vi in vids:
            frames = videos[vi]
            for end in end_times(frames, spec, eval_stride, clip_ends[vi]):
                bag = make_bag(frames, end, spec, max_groups, None)
                if not bag:
                    probs[vi].append((end, 0.0))
                    continue
                logit = batch_logits(model, [bag], device)[0]
                probs[vi].append((end, float(torch.sigmoid(logit))))
    scores = video_scores(probs, confirm_k, confirm_n)
    return scores, [labels[vi] for vi in vids]


def metrics_at(scores: dict[int, float], labels: dict[int, int], thr: float) -> dict[str, float]:
    tp = sum(1 for v, s in scores.items() if s >= thr and labels[v] == 1)
    fp = sum(1 for v, s in scores.items() if s >= thr and labels[v] == 0)
    npos = sum(1 for v in scores if labels[v] == 1)
    nneg = len(scores) - npos
    return {
        "recall": tp / npos if npos else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "fpr": fp / nneg if nneg else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Iskelet hacmi kavga modeli egitimi")
    ap.add_argument("--tracks", required=True, help="Ham takip onbellegi (.pkl)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output", default="runs/fight_volume/best.pt")
    ap.add_argument("--dev-ratio", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--sample-stride", type=int, default=4)
    ap.add_argument("--eval-stride", type=int, default=8, help="~eval_interval_s * 15 fps")
    ap.add_argument("--max-groups", type=int, default=3)
    ap.add_argument("--confirm-k", type=int, default=2)
    ap.add_argument("--confirm-n", type=int, default=3)
    ap.add_argument("--max-dev-fpr", type=float, default=0.10,
                    help="Esik: dev'de yanlis alarm orani bu degeri asmayan en dusuk esik")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        ("cpu" if args.device == "auto" else args.device)
    )
    cfg = load_config(args.config).model
    spec = VolumeSpec(min_confidence=cfg.keypoint_conf_threshold)

    with open(args.tracks, "rb") as fh:
        tracked = pickle.load(fh)  # noqa: S301 - kendi onbellegimiz
    videos = [
        smoothed_frames(
            frames, smooth_keypoints=cfg.smooth_keypoints, min_cutoff=cfg.smooth_min_cutoff,
            beta=cfg.smooth_beta, min_confidence=cfg.keypoint_conf_threshold,
        )
        for _, _, frames in tracked
    ]
    labels = [int(label) for _, label, _ in tracked]
    clip_ends = [frames[-1][0] if frames else 0.0 for _, _, frames in tracked]

    # Tabakali, video bazli dev ayirma
    rng = random.Random(args.seed)
    dev: list[int] = []
    for cls in (0, 1):
        ids = [i for i, y in enumerate(labels) if y == cls]
        rng.shuffle(ids)
        dev += ids[: round(len(ids) * args.dev_ratio)]
    dev_set = set(dev)
    train_ids = [i for i in range(len(videos)) if i not in dev_set]

    all_samples = build_samples(videos, clip_ends, spec, args.sample_stride)
    train_samples = [s for s in all_samples if s[0] not in dev_set]
    covered = {s[0] for s in all_samples}
    logger.info(
        "video: %d (train %d, dev %d); grup bulunan video: kavga %d/%d, normal %d/%d; "
        "egitim penceresi: %d",
        len(videos), len(train_ids), len(dev),
        sum(1 for i in covered if labels[i] == 1), sum(labels),
        sum(1 for i in covered if labels[i] == 0), len(labels) - sum(labels),
        len(train_samples),
    )

    model = SkeletonVolumeNet(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_pos = sum(labels[v] for v, _ in train_samples)
    n_neg = len(train_samples) - n_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    aug_rng = random.Random(args.seed + 1)
    label_map = dict(enumerate(labels))

    best_auc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_samples[:]
        aug_rng.shuffle(order)
        started, total = time.time(), 0.0
        for b in range(0, len(order), args.batch_size):
            chunk = order[b : b + args.batch_size]
            bags = [make_bag(videos[v], e, spec, args.max_groups, aug_rng) for v, e in chunk]
            y = torch.tensor([labels[v] for v, _ in chunk], dtype=torch.float32, device=device)
            loss = loss_fn(batch_logits(model, bags, device), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(chunk)
        sched.step()
        scores, ys = evaluate(model, videos, clip_ends, labels, dev, spec, args.eval_stride,
                              args.max_groups, args.confirm_k, args.confirm_n, device)
        dev_auc = auc([scores[v] for v in dev], ys)
        m = metrics_at(scores, label_map, 0.5)
        logger.info(
            "epoch %d  loss %.4f  dev AUC %.3f  @0.5 R %.3f P %.3f FPR %.3f  (%.0f sn)",
            epoch, total / len(order), dev_auc, m["recall"], m["precision"], m["fpr"],
            time.time() - started,
        )
        if dev_auc > best_auc:
            best_auc, best_state, best_epoch = dev_auc, copy.deepcopy(model.state_dict()), epoch

    assert best_state is not None
    model.load_state_dict(best_state)
    scores, _ = evaluate(model, videos, clip_ends, labels, dev, spec, args.eval_stride,
                         args.max_groups, args.confirm_k, args.confirm_n, device)
    threshold = 0.5
    for thr in np.arange(0.05, 0.96, 0.01):
        if metrics_at(scores, label_map, float(thr))["fpr"] <= args.max_dev_fpr:
            threshold = round(float(thr), 2)
            break
    final = metrics_at(scores, label_map, threshold)
    logger.info("en iyi epoch %d, dev AUC %.3f, esik %.2f -> %s", best_epoch, best_auc,
                threshold, final)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "spec": spec.to_dict(),
            "width": args.width,
            "threshold": threshold,
            "confirm_k": args.confirm_k,
            "confirm_n": args.confirm_n,
            "eval_interval_s": args.eval_stride / 15.0,
            "dev": {"auc": best_auc, "epoch": best_epoch, **final},
        },
        out,
    )
    logger.info("Kaydedildi: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
