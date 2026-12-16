"""WEAPON kirpinti-domaini setini train/val'e boler ve data.yaml uretir.

`mine_hand_crop_dataset.py` ciktisi (flat images/ + labels/) uzerinde calisir.
Kirpinti dosya adi `<kaynak_stem>_<left|right>_<10hex>` oldugundan, AYNI kaynak
kareden gelen kirpintilar (ardisik video kareleri = neredeyse ayni) tek bir
gruba toplanir ve hep birlikte ayni split'e atilir. Boylece val metrikleri
kare-sizintisiyla sismez.

Split, Ultralytics'in destekledigi txt-liste bicimiyle yazilir: train.txt ve
val.txt, her satirda `path:`e (data.yaml koku) gore GORECELI bir goruntu yolu.
Hicbir dosya kopyalanmaz/tasinmaz (103k kucuk dosya Windows'ta cok yavas).

Ornek:
    python scripts/split_handcrop_dataset.py \\
        --root data/raw/weapon_handcrops --val-ratio 0.1 --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Kirpinti adinin sonundaki _<side>_<10hex> ekini sok -> kaynak kare stem'i
_CROP_SUFFIX = re.compile(r"_(left|right)_[0-9a-f]{10}$")
_CLASS_NAMES = {0: "handgun", 1: "long_gun", 2: "knife"}


def source_stem(crop_stem: str) -> str:
    """Kirpinti stem'inden kaynak kare stem'ini turetir (sizinti-onleyen grup)."""
    return _CROP_SUFFIX.sub("", crop_stem)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WEAPON kirpinti seti train/val bolucu")
    p.add_argument("--root", required=True, help="mine_hand_crop_dataset.py ciktisi")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--images-base",
        default=None,
        help="train/val.txt'de goruntu kok yolu (or. Kaggle: /kaggle/input/.../images). "
        "Verilmezse yerel mutlak images/ yolu.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.root)
    img_dir = root / "images"
    lbl_dir = root / "labels"
    if not img_dir.is_dir():
        raise SystemExit(f"images/ bulunamadi: {img_dir}")

    # Goruntuleri kaynak-kare grubuna topla
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in img_dir.iterdir():
        if p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file():
            groups[source_stem(p.stem)].append(p)
    group_keys = sorted(groups)
    n_crops = sum(len(v) for v in groups.values())
    print(f"Toplam kirpinti: {n_crops} | kaynak grup: {len(group_keys)}")

    rng = random.Random(args.seed)
    rng.shuffle(group_keys)
    n_val = int(len(group_keys) * args.val_ratio)
    val_keys = set(group_keys[:n_val])

    train_imgs: list[Path] = []
    val_imgs: list[Path] = []
    for key in group_keys:
        (val_imgs if key in val_keys else train_imgs).extend(groups[key])

    # Sinif/pozitif/negatif sayimi (split bazli), tek gecis
    def tally(imgs: list[Path]) -> tuple[int, int, Counter]:
        pos = neg = 0
        cls: Counter[int] = Counter()
        for img in imgs:
            lf = lbl_dir / f"{img.stem}.txt"
            text = lf.read_text().strip() if lf.is_file() else ""
            if not text:
                neg += 1
                continue
            pos += 1
            for line in text.splitlines():
                try:
                    cls[int(line.split()[0])] += 1
                except (ValueError, IndexError):
                    pass
        return pos, neg, cls

    tr_pos, tr_neg, tr_cls = tally(train_imgs)
    va_pos, va_neg, va_cls = tally(val_imgs)

    # train.txt / val.txt -- MUTLAK posix yollar. Ultralytics txt-liste icindeki
    # goreceli yollari (`./` oneki yoksa) calisma dizinine gore cozer, `path:`e
    # gore DEGIL; bu yuzden yerel egitimde bulunamaz. Mutlak yol her ortamda
    # guvenli (Kaggle icin yeniden uret). `images_base` ile kok degistirilebilir.
    def write_list(name: str, imgs: list[Path]) -> None:
        base = Path(args.images_base) if args.images_base else (root / "images").resolve()
        lines = [(base / img.name).as_posix() for img in imgs]
        (root / name).write_text("\n".join(sorted(lines)) + "\n")

    write_list("train.txt", train_imgs)
    write_list("val.txt", val_imgs)

    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        f"# WEAPON kirpinti-domaini (hand-crop) egitim seti -- "
        f"scripts/mine_hand_crop_dataset.py + split_handcrop_dataset.py\n"
        f"path: {root.resolve().as_posix()}\n"
        f"train: train.txt\n"
        f"val: val.txt\n"
        f"names:\n"
        f"  0: handgun\n"
        f"  1: long_gun\n"
        f"  2: knife\n"
    )

    print("=" * 60)
    print("Split tamamlandi")
    print("=" * 60)
    print(f"TRAIN: {len(train_imgs)} kirpinti | poz {tr_pos} / neg {tr_neg} "
          f"(neg %{100*tr_neg/max(len(train_imgs),1):.0f})")
    for k in sorted(tr_cls):
        print(f"   {_CLASS_NAMES.get(k,k):<9}: {tr_cls[k]} kutu")
    print(f"VAL:   {len(val_imgs)} kirpinti | poz {va_pos} / neg {va_neg} "
          f"(neg %{100*va_neg/max(len(val_imgs),1):.0f})")
    for k in sorted(va_cls):
        print(f"   {_CLASS_NAMES.get(k,k):<9}: {va_cls[k]} kutu")
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()
