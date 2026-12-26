"""WEAPON kirpinti-domaini setini VIDEO bazli train/val'e boler ve data.yaml uretir.

`mine_hand_crop_dataset.py` / `mine_video_hard_negatives.py` ciktilari (her biri
images/ + labels/) uzerinde calisir; birden cok `--root` verilebilir.

Sizinti dersi (2026-12-24): eski surum kirpintilari yalnizca KAYNAK KARE bazinda
grupluyordu; ayni videonun art arda kareleri (neredeyse ayni goruntu) train ve
val'e dagiliyordu ve val metrikleri sisiyordu (CCTV mock attack'in 15 bolumunun
15'i iki tarafta da vardi). Bu surum her kirpintiyi KAYNAK VIDEOYA / KOLEKSIYONA
indirger (`video_group_key`):
  - CCTV mock attack: `Cam5-From09-47-49To09-48-30_x264` gibi bolum adi; ayni
    bolumun farkli veri setlerindeki kopyalari (Roboflow yeniden paketlemesi) da
    ayni gruba duser.
  - Video madencisi ciktisi (`<prefix>_<video>_f<kare>`): video adi.
  - Diger: `srcN_<set>_` ve `train_/test_` onekleri ile sondaki kare/sira
    numaralari atilir (ayni kaynaktan ardisik kareler ve farkli setlerdeki ayni
    goruntu koleksiyonu tek grup olur).

`--holdout` dosyasindaki grup anahtarlari (satir basina bir tane) ne train'e ne
val'e girer: olay duzeyi recall testi icin ayrilmis silahli videolardir.

Val, gruplar karistirilip hedef kirpinti sayisini asmayacak sekilde acgozlu
doldurulur (dev bir grup val'i tek basina doldurmaz, train'de kalir).

Ornek:
    python scripts/split_handcrop_dataset.py \\
        --root data/raw/weapon_handcrops --root data/raw/weapon_handcrops_rwfneg \\
        --holdout configs/weapon_holdout_segments.txt \\
        --out data/raw/weapon_split_v2 --val-ratio 0.1 --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Kirpinti adinin sonundaki _<side>_<10hex> eki -> kaynak kare stem'i
_CROP_SUFFIX = re.compile(r"_(left|right)_[0-9a-f]{10}$")
_DOWNSCALE_SUFFIX = re.compile(r"_ds\d+$")
_CAM_SEGMENT = re.compile(r"(Cam\d+-From.+?)_frame_\d+")
_VIDEO_MINER = re.compile(r"^([a-z]+neg)_(.+)_f\d+$")
_SOURCE_PREFIX = re.compile(r"^src\d+_[a-z0-9]+_(?:\d+_)?(?:(?:train|test|valid|val)_)?")
_ROBOFLOW_TAIL = re.compile(r"(?:_(?:jpg|jpeg|png|bmp))?\.rf\.[0-9a-f]+$")
_EXT_TAIL = re.compile(r"_(?:jpg|jpeg|png|bmp)$", re.IGNORECASE)
_AUG_TAIL = re.compile(r"__.*$")
_NUM_TAIL = re.compile(r"[ _\-(]*(?:frame|img|T)?[_\-]?\d+\)?$")
_CLASS_NAMES = {0: "handgun", 1: "long_gun", 2: "knife"}


def source_stem(crop_stem: str) -> str:
    """Kirpinti stem'inden kaynak kare stem'ini turetir."""
    return _DOWNSCALE_SUFFIX.sub("", _CROP_SUFFIX.sub("", crop_stem))


def video_group_key(crop_stem: str) -> str:
    """Kirpintiyi kaynak videoya/koleksiyona indirger (sizintisiz bolme grubu)."""
    s = source_stem(crop_stem)
    m = _CAM_SEGMENT.search(s)
    if m:
        return "cam:" + m.group(1)
    m = _VIDEO_MINER.match(s)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    s = _ROBOFLOW_TAIL.sub("", s)
    s = _SOURCE_PREFIX.sub("", s)
    s = _AUG_TAIL.sub("", s)
    while True:
        t = _NUM_TAIL.sub("", _EXT_TAIL.sub("", s))
        if t == s or not t:
            break
        s = t
    return "set:" + s.lower()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WEAPON kirpinti seti video bazli bolucu")
    p.add_argument("--root", action="append", required=True, help="images/ + labels/ koku")
    p.add_argument("--out", default=None, help="train/val.txt + data.yaml klasoru (vars: ilk root)")
    p.add_argument("--holdout", default=None, help="Disarida tutulacak grup anahtarlari dosyasi")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p


def _is_positive(img: Path) -> tuple[bool, list[int]]:
    lf = img.parent.parent / "labels" / f"{img.stem}.txt"
    text = lf.read_text().strip() if lf.is_file() else ""
    if not text:
        return False, []
    cls = []
    for line in text.splitlines():
        try:
            cls.append(int(line.split()[0]))
        except (ValueError, IndexError):
            pass
    return True, cls


def main() -> None:
    args = build_parser().parse_args()
    roots = [Path(r) for r in args.root]
    out = Path(args.out) if args.out else roots[0]
    out.mkdir(parents=True, exist_ok=True)
    holdout: set[str] = set()
    if args.holdout:
        holdout = {
            ln.strip() for ln in Path(args.holdout).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        }

    groups: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        img_dir = root / "images"
        if not img_dir.is_dir():
            raise SystemExit(f"images/ bulunamadi: {img_dir}")
        for p in img_dir.iterdir():
            if p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file():
                groups[video_group_key(p.stem)].append(p.resolve())

    held = {k: v for k, v in groups.items() if k in holdout}
    missing = holdout - held.keys()
    if missing:
        print(f"UYARI: holdout'ta olup veride bulunmayan grup: {sorted(missing)}")
    keys = sorted(k for k in groups if k not in holdout)
    n_total = sum(len(groups[k]) for k in keys)
    target = n_total * args.val_ratio
    print(f"Kirpinti: {n_total} (+{sum(len(v) for v in held.values())} holdout) | "
          f"grup: {len(keys)}")

    rng = random.Random(args.seed)
    rng.shuffle(keys)
    val_keys: set[str] = set()
    n_val = 0
    for k in keys:
        if n_val + len(groups[k]) <= target * 1.02:
            val_keys.add(k)
            n_val += len(groups[k])
        if n_val >= target:
            break

    train_imgs = [p for k in keys if k not in val_keys for p in groups[k]]
    val_imgs = [p for k in val_keys for p in groups[k]]

    def write_list(name: str, imgs: list[Path]) -> None:
        (out / name).write_text("\n".join(sorted(p.as_posix() for p in imgs)) + "\n")

    write_list("train.txt", train_imgs)
    write_list("val.txt", val_imgs)
    (out / "val_groups.txt").write_text("\n".join(sorted(val_keys)) + "\n")
    (out / "data.yaml").write_text(
        "# WEAPON kirpinti seti, video bazli sizintisiz bolme -- "
        "scripts/split_handcrop_dataset.py\n"
        f"path: {out.resolve().as_posix()}\n"
        "train: train.txt\nval: val.txt\nnames:\n  0: handgun\n  1: long_gun\n  2: knife\n"
    )

    for name, imgs in (("TRAIN", train_imgs), ("VAL", val_imgs)):
        pos = neg = 0
        cls: Counter[int] = Counter()
        for img in imgs:
            is_pos, c = _is_positive(img)
            pos += is_pos
            neg += not is_pos
            cls.update(c)
        print(f"{name}: {len(imgs)} kirpinti | poz {pos} / neg {neg} "
              f"(neg %{100 * neg / max(len(imgs), 1):.0f}) | "
              + ", ".join(f"{_CLASS_NAMES.get(k, k)} {cls[k]}" for k in sorted(cls)))
    print(f"data.yaml: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
