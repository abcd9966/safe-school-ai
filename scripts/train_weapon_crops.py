"""WEAPON el-kirpintisi dedektoru egitimi (CLAUDE.md Bolum 2.1).

`split_handcrop_dataset.py` ciktisi data.yaml ile Ultralytics egitimi. Gercek
egitim kosusu kullanici onayiyla baslatilir (CLAUDE.md Bolum 11).

Ornek (mevcut modelden ince ayar, kucuk/bulanik kirpintilar ve video
zor-negatifleri eklenmis set):
    python scripts/train_weapon_crops.py --data data/raw/weapon_split_v2/data.yaml \\
        --base runs/weapon_crop_full/best.pt --imgsz 320 --epochs 15 --name weapon_crop_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ultralytics.models.yolo.detect.train as detect_train
from ultralytics import YOLO


def limit_val_workers(val_workers: int) -> None:
    """Dogrulama yukleyicisinin is parcacigi sayisini sinirla.

    Ultralytics dogrulamada `workers * 2` alt surec acar; Windows'ta her biri
    ~1 GB bellek tutar ve 16 GB'lik makinede tur sonunda bellek tukenir.
    """
    original = detect_train.build_dataloader

    def build(dataset, batch, workers, shuffle=True, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if not shuffle:
            workers = val_workers
        return original(dataset, batch, workers, shuffle, *args, **kwargs)

    detect_train.build_dataloader = build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True)
    p.add_argument("--base", default="runs/weapon_crop_full/best.pt")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--val-workers", type=int, default=0)
    p.add_argument("--mosaic", type=float, default=0.5)
    p.add_argument("--close-mosaic", type=int, default=3)
    p.add_argument("--lr0", type=float, default=0.002)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="weapon_crop_v2")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    limit_val_workers(args.val_workers)

    if args.resume:
        YOLO(f"{args.project}/{args.name}/weights/last.pt").train(resume=True)
        return
    YOLO(args.base).train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        optimizer="SGD",
        lr0=args.lr0,
        warmup_epochs=1,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        patience=6,
        plots=True,
    )


if __name__ == "__main__":
    main()
