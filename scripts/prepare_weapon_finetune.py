"""weapon_m ince-ayar veri setini hazirlar (CCTV domain + zor negatifler).

Amac (bkz. PROFILE_RTX3050.md): mevcut weapon_m katalogda iyi ama sahada
(uzak/kalabalik) telefon/sopa gibi nesneleri silah saniyor. Bu script, ince
ayar icin odakli bir set kurar:
  - Katalog pozitifleri (full_v2'den bir ornek) -> bilgi korunur, unutma onlenir
  - CCTV gercek domain (silahli kareler + silahsiz arka plan)
  - Zor negatifler: Sohas benzer-nesneler + varsa AI bahce sahneleri
    (data/hard_negatives alt klasorleri dahil, ozyinelemeli toplanir)

Sonra train_weapon.build_dataset ile birlestirip train/val'e boler ve bir
`data.yaml` yazar. Egitim weapon_m'den baslatilir (--base-weights).

Ornek:
    python scripts/prepare_weapon_finetune.py
    # -> data/raw/weapon_finetune/data.yaml + onerilen egitim komutu
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from scripts.train_weapon import _is_image, build_dataset

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _flatten_catalog_sample(catalog: Path, n: int, dest: Path, seed: int) -> int:
    """full_v2/images/train'den rastgele n pozitifi duz images/+labels/ olarak kopyalar."""
    src_images = catalog / "images" / "train"
    src_labels = catalog / "labels" / "train"
    if not src_images.is_dir():
        raise SystemExit(f"Katalog train bolmesi yok: {src_images}")

    images = [p for p in src_images.iterdir() if _is_image(p)]
    random.Random(seed).shuffle(images)
    images = images[:n]

    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    count = 0
    for img in images:
        label = src_labels / f"{img.stem}.txt"
        # Yalnizca etiketli (pozitif) kareleri al; bos etiket katalog arka planidir
        if not label.exists() or not label.read_text(encoding="utf-8").strip():
            continue
        shutil.copy2(img, dest / "images" / img.name)
        shutil.copy2(label, dest / "labels" / f"{img.stem}.txt")
        count += 1
    return count


def _gather_images_recursive(roots: list[Path], dest: Path) -> int:
    """Verilen klasorlerdeki tum goruntuleri (alt klasorler dahil) duz dest'e toplar."""
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTS:
                # Ad cakismasini onlemek icin kok adini one ekle
                out_name = f"{root.name}_{path.parent.name}_{path.name}"
                shutil.copy2(path, dest / out_name)
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="weapon_m ince-ayar seti hazirlayici")
    parser.add_argument("--catalog", default="data/raw/weapon_dataset_full_v2")
    parser.add_argument("--catalog-sample", type=int, default=10000)
    parser.add_argument("--cctv", default="data/raw/cctv_guns_yolo")
    parser.add_argument(
        "--hard-neg",
        action="append",
        default=["data/raw/hard_neg_sohas", "data/hard_negatives"],
        help="Zor negatif klasoru (ozyinelemeli; tekrarlanabilir)",
    )
    parser.add_argument("--output", default="data/raw/weapon_finetune")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-weights", default="runs/weapon/weapon_m/weights/best.pt")
    args = parser.parse_args()

    output = Path(args.output)
    staging = output / "_staging"
    catalog_flat = staging / "catalog"
    hardneg_flat = staging / "hardneg"

    # catalog-sample 0: katalog atlanir (delta paketi -- katalog Kaggle'da zaten var)
    source_dirs = [Path(args.cctv)]
    n_cat = 0
    if args.catalog_sample > 0:
        n_cat = _flatten_catalog_sample(
            Path(args.catalog), args.catalog_sample, catalog_flat, args.seed
        )
        source_dirs.insert(0, catalog_flat)
    n_hn = _gather_images_recursive([Path(p) for p in args.hard_neg], hardneg_flat)
    print(f"Katalog pozitif ornegi: {n_cat} | toplanan zor negatif: {n_hn}")

    data_yaml = build_dataset(
        source_dirs=source_dirs,
        hard_negative_dirs=[hardneg_flat],
        output_dir=output,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("\n=== Hazir ===")
    print(f"data.yaml: {data_yaml}")
    print("Ince ayar (yerel GPU) icin:")
    print(
        f"  .venv/Scripts/python.exe -c \"from ultralytics import YOLO; "
        f"YOLO(r'{args.base_weights}').train(data=r'{data_yaml}', epochs=50, "
        f"imgsz=640, device=0)\""
    )
    print(
        "Kaggle icin: output klasorunu zip'leyip yukleyin, data.yaml yolunu "
        "Kaggle'a gore guncelleyin."
    )


if __name__ == "__main__":
    main()
