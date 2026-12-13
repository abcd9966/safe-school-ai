"""FASDD_CV veri setini deterministik olarak 70/15/15 (train/val/test) bolup
Kaggle'a yuklemeye hazir zip arsivi (`fasdd_cv_kaggle.zip`) uretir.

Kaynak klasor (`images/` + `labels/`, 0: smoke, 1: fire) degistirilmez.
Kaggle dosya adi kisitlamalari icin guvenli karakter temizligi yapar ve
Windows ozel `path:` satiri icermeyen `data.yaml` ekler.
"""

from __future__ import annotations

import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_VAL_RATIO = 0.15
_TEST_RATIO = 0.15
_SEED = 42


def _clean_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._\-]", "_", name)
    return re.sub(r"_+", "_", s)


def _split_assignment(count: int, val_ratio: float, test_ratio: float, seed: int) -> list[str]:
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    n_val = round(count * val_ratio)
    n_test = round(count * test_ratio)

    assignment = ["train"] * count
    for position, original_index in enumerate(indices):
        if position < n_val:
            assignment[original_index] = "val"
        elif position < n_val + n_test:
            assignment[original_index] = "test"
    return assignment


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"data\raw\smoke_fire_datasets\fasdd_cv")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"data\raw\fasdd_cv_kaggle.zip")

    src_images = src / "images"
    src_labels = src / "labels"
    if not src_images.is_dir():
        sys.exit(f"Kaynak images klasoru bulunamadi: {src_images}")

    images = sorted(
        p for p in src_images.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not images:
        sys.exit(f"Hic goruntu bulunamadi: {src_images}")

    clean_names = [_clean_name(p.name) for p in images]
    dups = [k for k, v in Counter(clean_names).items() if v > 1]
    if dups:
        sys.exit(f"Dosya adi cakismasi var ({len(dups)}): {dups[:10]}")

    splits = _split_assignment(len(images), _VAL_RATIO, _TEST_RATIO, _SEED)
    split_counts = Counter(splits)

    data_yaml = (
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: smoke\n"
        "  1: fire\n"
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", allowZip64=True) as zout:
        zout.writestr(
            "fasdd_cv/data.yaml", data_yaml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED
        )

        for i, (img_path, clean_img_name, split) in enumerate(
            zip(images, clean_names, splits, strict=True), 1
        ):
            zout.write(
                img_path,
                arcname=f"fasdd_cv/images/{split}/{clean_img_name}",
                compress_type=zipfile.ZIP_STORED,
            )

            lbl_path = src_labels / f"{img_path.stem}.txt"
            lbl_bytes = lbl_path.read_bytes() if lbl_path.exists() else b""
            clean_stem = Path(clean_img_name).stem
            zout.writestr(
                f"fasdd_cv/labels/{split}/{clean_stem}.txt",
                lbl_bytes,
                compress_type=zipfile.ZIP_DEFLATED,
            )

            if i % 20000 == 0:
                print(f"{i}/{len(images)}")

    print(
        f"Tamam: {len(images)} goruntu+etiket -> {dst} "
        f"(train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
