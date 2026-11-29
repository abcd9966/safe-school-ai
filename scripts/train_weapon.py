"""Silah/bicak veri setlerini YOLO formatinda birlestirip ince ayar
(fine-tune) egitimi yapan script (CLAUDE.md Bolum 2.1).

Beklenen girdi yapisi: her kaynak klasor zaten YOLO formatinda
(`images/`, `labels/`) olmalidir -- `images/<ad>.jpg` + `labels/<ad>.txt`
("class_id cx cy w h", [0,1] normalize koordinatlar). Bu script, farkli
kaynaklardan (ornegin Granada tabanca veri seti, Sohas) gelen klasorleri
tek bir egitim setinde birlestirir ve ince ayar egitimini baslatir.

Zor negatif klasoru (--hard-negatives), nesne icermeyen goruntuleri
(telefon, semsiye, sopa, matara, kalem kutusu, oyuncak tabanca elinde
tutan kisiler -- CLAUDE.md: "zor negatifler zorunlu") bos etiket
dosyalariyla egitim setine arka plan ornegi olarak ekler.
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

CLASS_NAMES = ["handgun", "long_gun", "knife"]
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES


def _copy_labeled_source(
    source_dir: Path, dest_images: Path, dest_labels: Path, prefix: str
) -> int:
    """Bir kaynagin images/+labels/ iceriklerini birlesik sete kopyalar."""
    src_images = source_dir / "images"
    src_labels = source_dir / "labels"
    if not src_images.is_dir():
        raise FileNotFoundError(f"{source_dir} icinde 'images' klasoru yok")

    count = 0
    for image_path in sorted(src_images.iterdir()):
        if not _is_image(image_path):
            continue
        dest_name = f"{prefix}_{image_path.name}"
        shutil.copy2(image_path, dest_images / dest_name)

        label_path = src_labels / f"{image_path.stem}.txt"
        dest_label_path = dest_labels / f"{Path(dest_name).stem}.txt"
        if label_path.exists():
            shutil.copy2(label_path, dest_label_path)
        else:
            dest_label_path.write_text("", encoding="utf-8")  # etiketsiz = arka plan
        count += 1
    return count


def _copy_hard_negatives(hn_dir: Path, dest_images: Path, dest_labels: Path, prefix: str) -> int:
    """Zor negatif goruntuleri bos etiketle (nesne yok) ekler."""
    src_images = hn_dir / "images" if (hn_dir / "images").is_dir() else hn_dir
    if not src_images.is_dir():
        raise FileNotFoundError(f"{hn_dir} icinde goruntu bulunamadi")

    count = 0
    for image_path in sorted(src_images.iterdir()):
        if not _is_image(image_path):
            continue
        dest_name = f"{prefix}_{image_path.name}"
        shutil.copy2(image_path, dest_images / dest_name)
        (dest_labels / f"{Path(dest_name).stem}.txt").write_text("", encoding="utf-8")
        count += 1
    return count


def _split_assignment(count: int, val_ratio: float, test_ratio: float, seed: int) -> list[str]:
    """Her indekse (sabit `seed` ile deterministik) "train"/"val"/"test"
    atar. Ayni seed, ayni sayida goruntu icin her zaman ayni bolmeyi uretir
    -- tekrarlanabilirlik icin onemlidir."""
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


def _apply_split(
    images_dir: Path, labels_dir: Path, val_ratio: float, test_ratio: float, seed: int
) -> None:
    """Duz images/+labels/ icindeki dosyalari train/val/(test) alt
    klasorlerine tasir (kopyalamaz -- ayni output_dir icinde oldugu icin
    `Path.rename` yeterli ve hizlidir)."""
    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file())
    assignment = _split_assignment(len(image_paths), val_ratio, test_ratio, seed)

    splits = ("train", "val", "test") if test_ratio > 0 else ("train", "val")
    for split_name in splits:
        (images_dir / split_name).mkdir(exist_ok=True)
        (labels_dir / split_name).mkdir(exist_ok=True)

    for image_path, split_name in zip(image_paths, assignment, strict=True):
        label_path = labels_dir / f"{image_path.stem}.txt"
        image_path.rename(images_dir / split_name / image_path.name)
        if label_path.exists():
            label_path.rename(labels_dir / split_name / label_path.name)


def build_dataset(
    source_dirs: list[Path],
    hard_negative_dirs: list[Path],
    output_dir: Path,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> Path:
    """Kaynaklari ve zor negatifleri birlestirip bir `data.yaml` uretir, yolunu dondurur.

    `val_ratio`/`test_ratio` varsayilan olarak 0'dir: bu durumda train=val
    (kucuk ornek setlerde veya mekanizma dogrulamasinda kullanilir, CLAUDE.md
    Bolum 2.1'deki hedefler icin GECERLI BIR DEGERLENDIRME DEGILDIR). Gercek
    bir egitim icin ikisi de sifirdan buyuk verilmeli -- bu durumda goruntuler
    `images/train`, `images/val`, (varsa) `images/test` alt klasorlerine
    sabit bir `seed` ile rastgele bolunur.
    """
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio, 1.0'dan kucuk olmali (egitim verisi kalmali)")

    total = 0
    for i, source_dir in enumerate(source_dirs):
        total += _copy_labeled_source(source_dir, images_dir, labels_dir, prefix=f"src{i}")
    for i, hn_dir in enumerate(hard_negative_dirs):
        total += _copy_hard_negatives(hn_dir, images_dir, labels_dir, prefix=f"hardneg{i}")

    if total == 0:
        raise ValueError("Birlestirilen veri setinde hic goruntu yok")

    if val_ratio > 0 or test_ratio > 0:
        _apply_split(images_dir, labels_dir, val_ratio, test_ratio, seed)
        data_yaml = {
            "path": str(output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": dict(enumerate(CLASS_NAMES)),
        }
        if test_ratio > 0:
            data_yaml["test"] = "images/test"
    else:
        data_yaml = {
            "path": str(output_dir.resolve()),
            "train": "images",
            # Kucuk ornek setlerde train=val kullanilir; gercek egitimde
            # val_ratio/test_ratio ile ayri bir dogrulama bolmesi olusturulur.
            "val": "images",
            "names": dict(enumerate(CLASS_NAMES)),
        }

    data_yaml_path = output_dir / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    logger.info("%d goruntu ile veri seti hazirlandi: %s", total, output_dir)
    return data_yaml_path


def train(data_yaml_path: Path, base_weights: str, epochs: int, imgsz: int, device: str) -> str:
    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml_path), epochs=epochs, imgsz=imgsz, device=device, verbose=False
    )
    return str(results.save_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Silah/bicak dedektoru icin veri setini hazirlar ve ince ayar egitimi yapar."
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="YOLO formatinda kaynak klasor (tekrarlanabilir)",
    )
    parser.add_argument(
        "--hard-negatives",
        action="append",
        default=[],
        help="Zor negatif goruntu klasoru (tekrarlanabilir)",
    )
    parser.add_argument("--output-dir", default="outputs/weapon_dataset")
    parser.add_argument("--base-weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help=(
            "Dogrulama (val) icin ayrilacak oran (0-1). 0 ise train=val "
            "(sadece mekanizma dogrulamasi icin; gercek egitimde >0 olmali)."
        ),
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.0,
        help="Ayri bir test bolmesi icin oran (0-1); 0 ise test bolmesi olusturulmaz.",
    )
    parser.add_argument("--split-seed", type=int, default=42, help="train/val/test bolme seed'i")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    if not args.source:
        raise SystemExit("En az bir --source klasoru gerekli")

    output_dir = Path(args.output_dir)
    data_yaml_path = build_dataset(
        [Path(s) for s in args.source],
        [Path(h) for h in args.hard_negatives],
        output_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
    )
    save_dir = train(data_yaml_path, args.base_weights, args.epochs, args.imgsz, args.device)
    logger.info("Egitim tamamlandi, sonuclar: %s", save_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
