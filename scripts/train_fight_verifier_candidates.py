"""FIGHT dogrulayicisini, pipeline'in GERCEKTEN urettigi kural adaylari uzerinde egitir.

Neden: eski dogrulayici Kaggle'da ayri bir poz cikarimiyla uretilmis ikili
pencerelerle egitildi ve en iyi epoch'u RWF val uzerinde secildi. Oysa
cikarimda dogrulayici yalnizca kural dedektorunun aday ciftlerine (ByteTrack
parcalanmasi, One-Euro yumusatma ve kural esikleri dahil) bakar. WEAPON'da
ogrenilen ders burada da gecerli: egitim domaini = cikarim domaini.

Asamalar (hepsi yalnizca RWF-2000 TRAIN takip kaydi uzerinde):
  1. Madencilik: her train videosu TrackBuffer + FightDetector(kural, config)
     yolundan gecer; aday ciftlerin dogrulayicinin gorecegi pencere ozellikleri
     cikarilir (cift basina her `--stride`. aday, video basina en fazla
     `--max-windows`).
  2. 5 katli capraz dogrulama (video bazli, sinif dengeli): her kat icin model
     diger katlarla egitilir; videolar yeniden oynatilip TUM adaylari o videoyu
     gormemis kat modeliyle puanlanir (out-of-fold).
  3. Sistem duzeyi esik secimi: OOF olasiliklariyla her esik icin TAM alarm
     yolu (AlertManager k-of-n + cooldown) yeniden oynatilir; onceden sabitlenen
     olcut: yanlis alarm orani <= `--max-fpr` iken en yuksek recall.
  4. Son model tum train adaylariyla ayni tarifle yeniden egitilir; secilen
     esik checkpoint'e yazilir.
RWF val bu betikte HIC kullanilmaz; val olcumu ayrica, bir kez yapilir:
    python scripts/evaluate_fight_videos.py --load-tracks data/processed/rwf_val_tracks.pkl \\
        --verifier-weights runs/fight_pose_v2/best.pt --thresholds <secilen>

Ornek:
    python scripts/train_fight_verifier_candidates.py \\
        --tracks data/processed/rwf_train_tracks.pkl --output runs/fight_pose_v2/best.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from safeschool.alerts.models import EventCandidate, EventType
from safeschool.analysis.pose_fight_classifier import (
    DEFAULT_SEQ_LEN,
    PoseFightNet,
    augment_pair_features,
    extract_pair_features,
    save_fight_pose_checkpoint,
)
from safeschool.analysis.track_buffer import TrackBuffer
from safeschool.config import SafeSchoolConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import build_alert_manager
from scripts.evaluate_fight_videos import build_fight_detector
from scripts.train_fight_pose import PoseSequenceDataset

logger = logging.getLogger(__name__)


@dataclass
class VideoCandidates:
    """Bir videonun kare kare kural adaylari ve her adayin dogrulayici olasiligi."""

    label: int
    frames: list[tuple[float, list[tuple[EventCandidate, float]]]]


Replayed = Iterator[tuple[float, list[EventCandidate], list[np.ndarray]]]


def replay_candidates(frames: Any, config: SafeSchoolConfig, seq_len: int) -> Replayed:
    """Kayitli takibi cikarimdaki yoldan (TrackBuffer + kural) gecirir; her kare
    icin (zaman, adaylar, adaylarin dogrulayici pencere ozellikleri) uretir."""
    fc = config.detectors.fight
    min_conf = config.model.keypoint_conf_threshold
    detector = build_fight_detector(config, {})
    buffer = TrackBuffer(
        window_seconds=max(10.0, fc.window_s * 2),
        smooth_keypoints=config.model.smooth_keypoints,
        min_cutoff=config.model.smooth_min_cutoff,
        beta=config.model.smooth_beta,
        min_confidence=min_conf,
    )
    for now, observations in frames:
        buffer.update(observations, now=now)
        tracks = buffer.active_tracks()
        cands = detector.evaluate(tracks, camera_id="train", now=now)
        feats: list[np.ndarray] = []
        for cand in cands:
            id_a, id_b = cand.track_ids
            start = now - fc.window_s
            obs_a = [o for o in tracks[id_a].observations if o.timestamp >= start]
            obs_b = [o for o in tracks[id_b].observations if o.timestamp >= start]
            feats.append(
                extract_pair_features(obs_a, obs_b, seq_len=seq_len, min_confidence=min_conf)
            )
        yield now, cands, feats


def mine_training_windows(
    tracked: list[tuple[str, int, Any]],
    config: SafeSchoolConfig,
    max_windows: int,
    stride: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Egitim pencereleri: her cift icin her `stride`. adayin penceresi (ardisik
    pencereler neredeyse aynidir), video basina en fazla `max_windows`.
    Bellek icin float16 saklanir. (X, y, video_idx) dondurur."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    vids: list[int] = []
    started = time.time()
    for vid, (_path, label, frames) in enumerate(tracked):
        seen: dict[tuple[int, ...], int] = {}
        kept: list[np.ndarray] = []
        for _now, cands, feats in replay_candidates(frames, config, seq_len):
            for cand, feat in zip(cands, feats, strict=True):
                count = seen.get(cand.track_ids, 0)
                seen[cand.track_ids] = count + 1
                if count % stride == 0:
                    kept.append(feat.astype(np.float16))
        if len(kept) > max_windows:
            idx = np.sort(rng.choice(len(kept), size=max_windows, replace=False))
            kept = [kept[i] for i in idx]
        xs.extend(kept)
        ys.extend([int(label)] * len(kept))
        vids.extend([vid] * len(kept))
        if (vid + 1) % 200 == 0:
            logger.info("Madencilik %d/%d video (%.0f sn)", vid + 1, len(tracked),
                        time.time() - started)
    x = np.stack(xs) if xs else np.zeros((0, seq_len, 176), dtype=np.float16)
    return x, np.asarray(ys, dtype=np.int64), np.asarray(vids, dtype=np.int64)


def score_videos(
    tracked: list[tuple[str, int, Any]],
    config: SafeSchoolConfig,
    models: dict[int, PoseFightNet],
    video_fold: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> list[VideoCandidates]:
    """Her videonun TUM kural adaylarini, o videoyu gormemis kat modeliyle puanlar."""
    out: list[VideoCandidates] = []
    started = time.time()
    for vid, (_path, label, frames) in enumerate(tracked):
        model = models[int(video_fold[vid])]
        per_frame: list[tuple[float, list[tuple[EventCandidate, float]]]] = []
        for now, cands, feats in replay_candidates(frames, config, seq_len):
            probs = predict(model, np.stack(feats), device) if feats else []
            per_frame.append((now, list(zip(cands, (float(p) for p in probs), strict=True))))
        out.append(VideoCandidates(label=int(label), frames=per_frame))
        if (vid + 1) % 200 == 0:
            logger.info("OOF puanlama %d/%d video (%.0f sn)", vid + 1, len(tracked),
                        time.time() - started)
    return out


def video_folds(labels: list[int], n_folds: int, seed: int) -> np.ndarray:
    """Sinif dengeli, video bazli kat atamasi."""
    rng = random.Random(seed)
    folds = np.zeros(len(labels), dtype=np.int64)
    for cls in (0, 1):
        idx = [i for i, lab in enumerate(labels) if lab == cls]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            folds[i] = k % n_folds
    return folds


def train_one(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    device: torch.device,
    seed: int,
) -> PoseFightNet:
    """Sabit epoch sayisiyla egitir (epoch secimi icin tutulan veri kullanilmaz)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = PoseSequenceDataset(x, y, augment=True, seed=seed)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)
    model = PoseFightNet(feature_dim=int(x.shape[2]), hidden_dim=hidden_dim).to(device)
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def train_one_mil(
    x: np.ndarray,
    y: np.ndarray,
    vids: np.ndarray,
    *,
    epochs: int,
    videos_per_batch: int,
    lr: float,
    hidden_dim: int,
    device: torch.device,
    seed: int,
    pool_sharpness: float = 5.0,
) -> PoseFightNet:
    """Coklu ornek ogrenme (MIL): pencere etiketleri gurultulu oldugu icin.

    Normal videodaki HER aday pencere kesin negatiftir (pencere duzeyi kayip).
    Kavga videosunda ise yalnizca "en az bir pencere kavga" bilinir: pencere
    logit'leri yumusak maksimumla (log-ortalama-ustel) video logit'ine indirgenir
    ve video etiketiyle karsilastirilir. Sistemin karari da videoda en az bir
    alarm oldugu icin hedef dogrudan budur."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = {int(v): np.flatnonzero(vids == v) for v in np.unique(vids)}
    video_label = {v: int(y[idx[0]]) for v, idx in groups.items()}
    model = PoseFightNet(feature_dim=int(x.shape[2]), hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    bce = nn.BCEWithLogitsLoss()
    order = list(groups)
    for _ in range(epochs):
        model.train()
        rng.shuffle(order)
        for start in range(0, len(order), videos_per_batch):
            batch = order[start : start + videos_per_batch]
            feats: list[np.ndarray] = []
            owner: list[int] = []
            for j, v in enumerate(batch):
                for k in groups[v]:
                    feats.append(augment_pair_features(x[k].astype(np.float32), rng))
                    owner.append(j)
            logits = model(torch.from_numpy(np.stack(feats)).to(device))
            owner_t = torch.tensor(owner, device=device)
            terms: list[torch.Tensor] = []
            negative = torch.tensor(
                [video_label[batch[j]] == 0 for j in owner], device=device
            )
            if bool(negative.any()):
                neg_logits = logits[negative]
                terms.append(bce(neg_logits, torch.zeros_like(neg_logits)))
            bag_logits = []
            for j, v in enumerate(batch):
                if video_label[v] == 1:
                    window_logits = logits[owner_t == j]
                    bag_logits.append(
                        (
                            torch.logsumexp(pool_sharpness * window_logits, dim=0)
                            - math.log(len(window_logits))
                        )
                        / pool_sharpness
                    )
            if bag_logits:
                bags = torch.stack(bag_logits)
                terms.append(bce(bags, torch.ones_like(bags)))
            loss = torch.stack(terms).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def predict(model: PoseFightNet, x: np.ndarray, device: torch.device) -> np.ndarray:
    out: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            batch = torch.from_numpy(x[start : start + 2048]).to(device)
            out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,), dtype=np.float32)


def system_metrics(
    videos: list[VideoCandidates],
    threshold: float,
    config: SafeSchoolConfig,
) -> dict[str, float]:
    """Tam alarm yolunu (k-of-n, cooldown) esige gore yeniden oynatir."""
    tp = fp = n_pos = n_neg = 0
    delays: list[float] = []
    for video in videos:
        manager = build_alert_manager(config)
        first: float | None = None
        start_t = video.frames[0][0] if video.frames else 0.0
        for now, entries in video.frames:
            passed = [cand for cand, prob in entries if prob >= threshold]
            events = manager.process(passed, now=now)
            if first is None and any(e.event_type == EventType.FIGHT for e in events):
                first = now
        if video.label == 1:
            n_pos += 1
            if first is not None:
                tp += 1
                delays.append(first - start_t)
        else:
            n_neg += 1
            fp += int(first is not None)
    recall = tp / n_pos if n_pos else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "threshold": threshold,
        "recall": recall,
        "precision": precision,
        "fpr": fp / n_neg if n_neg else 0.0,
        "tp": float(tp),
        "fp": float(fp),
        "delay_s": float(np.mean(delays)) if delays else float("nan"),
    }


def select_threshold(rows: list[dict[str, float]], max_fpr: float) -> dict[str, float]:
    """Onceden sabit olcut: yanlis alarm <= max_fpr iken en yuksek recall;
    esitlikte daha yuksek precision."""
    eligible = [r for r in rows if r["fpr"] <= max_fpr]
    if not eligible:
        return max(rows, key=lambda r: (-r["fpr"], r["recall"]))
    return max(eligible, key=lambda r: (r["recall"], r["precision"]))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracks", default="data/processed/rwf_train_tracks.pkl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output", default="runs/fight_pose_v2/best.pt")
    ap.add_argument("--cache", default="data/processed/fight_candidate_windows_train.npz",
                    help="Egitim penceresi onbellegi (tekrar kosuda yeniden kullanilir)")
    ap.add_argument("--max-windows", type=int, default=40)
    ap.add_argument("--stride", type=int, default=5,
                    help="Ayni cift icin her N. adayin penceresi egitime girer")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--max-fpr", type=float, default=0.15)
    ap.add_argument("--mil", action="store_true",
                    help="Coklu ornek ogrenme (video torbasi) ile egit")
    ap.add_argument("--videos-per-batch", type=int, default=16)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-level", default="INFO")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    config = load_config(args.config)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    seq_len = DEFAULT_SEQ_LEN

    with open(args.tracks, "rb") as fh:
        tracked = pickle.load(fh)  # noqa: S301 - kendi dosyamiz
    logger.info("%d train videosu yuklendi", len(tracked))
    labels = [int(label) for _, label, _ in tracked]
    video_fold = video_folds(labels, args.folds, args.seed)

    cache = Path(args.cache)
    if cache.is_file():
        with np.load(cache) as data:
            x, y, vids = data["x"], data["y"], data["vids"]
        logger.info("Pencere onbellegi yuklendi: %s (%d pencere)", cache, len(x))
    else:
        x, y, vids = mine_training_windows(
            tracked, config, args.max_windows, args.stride, seq_len, args.seed
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, x=x, y=y, vids=vids)
        logger.info("Madencilik bitti: %d pencere, onbellek %s", len(x), cache)

    row_fold = video_fold[vids]

    def fit_model(mask: np.ndarray, seed: int) -> PoseFightNet:
        if args.mil:
            return train_one_mil(
                x[mask], y[mask], vids[mask], epochs=args.epochs,
                videos_per_batch=args.videos_per_batch, lr=args.lr,
                hidden_dim=args.hidden_dim, device=device, seed=seed,
            )
        return train_one(
            x[mask], y[mask], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            hidden_dim=args.hidden_dim, device=device, seed=seed,
        )

    models: dict[int, PoseFightNet] = {}
    for k in range(args.folds):
        fit = row_fold != k
        started = time.time()
        models[k] = fit_model(fit, args.seed + k)
        logger.info("Kat %d/%d: %d pencereyle egitildi (%.0f sn)",
                    k + 1, args.folds, int(fit.sum()), time.time() - started)

    videos = score_videos(tracked, config, models, video_fold, seq_len, device)
    has_cand = [any(entries for _, entries in v.frames) for v in videos]
    logger.info(
        "Kural adayi olan video: kavga %d/%d, normal %d/%d",
        sum(h and lab == 1 for h, lab in zip(has_cand, labels, strict=True)), sum(labels),
        sum(h and lab == 0 for h, lab in zip(has_cand, labels, strict=True)),
        len(labels) - sum(labels),
    )

    thresholds = [round(t, 2) for t in np.arange(0.30, 0.99, 0.02)]
    rows = [system_metrics(videos, t, config) for t in thresholds]
    rule_only = system_metrics(videos, 0.0, config)
    print(f"Kural tek basina (train): R {rule_only['recall']:.1%} / "
          f"yanlis alarm {rule_only['fpr']:.1%}")
    print(f"{'Esik':>6}{'Recall':>9}{'Precision':>11}{'Yanlis alarm':>14}")
    for r in rows:
        print(f"{r['threshold']:>6.2f}{r['recall']:>9.1%}{r['precision']:>11.1%}{r['fpr']:>14.1%}")
    chosen = select_threshold(rows, args.max_fpr)
    print(f"Secilen esik (OOF, yanlis alarm <= {args.max_fpr:.0%}): {chosen['threshold']:.2f} "
          f"-> R {chosen['recall']:.1%} / P {chosen['precision']:.1%} / "
          f"yanlis alarm {chosen['fpr']:.1%}")

    final = fit_model(np.ones(len(x), dtype=bool), args.seed)
    metrics = {
        "oof_recall": chosen["recall"],
        "oof_precision": chosen["precision"],
        "oof_fpr": chosen["fpr"],
        "train_windows": float(len(x)),
    }
    save_fight_pose_checkpoint(
        args.output, final.cpu(), seq_len=seq_len,
        min_confidence=config.model.keypoint_conf_threshold,
        threshold=float(chosen["threshold"]), metrics=metrics,
    )
    report = Path(args.output).with_suffix(".json")
    report.write_text(
        json.dumps({"chosen": chosen, "rule_only": rule_only, "sweep": rows,
                    "args": vars(args)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Model: {args.output}  rapor: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
