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


def build_dataset(
    source_dirs: list[Path], hard_negative_dirs: list[Path], output_dir: Path
) -> Path:
    """Kaynaklari ve zor negatifleri birlestirip bir `data.yaml` uretir, yolunu dondurur."""
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for i, source_dir in enumerate(source_dirs):
        total += _copy_labeled_source(source_dir, images_dir, labels_dir, prefix=f"src{i}")
    for i, hn_dir in enumerate(hard_negative_dirs):
        total += _copy_hard_negatives(hn_dir, images_dir, labels_dir, prefix=f"hardneg{i}")

    if total == 0:
        raise ValueError("Birlestirilen veri setinde hic goruntu yok")

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images",
        # Kucuk ornek setlerde train=val kullanilir; gercek egitimde ayri
        # bir dogrulama bolmesi olusturulmalidir.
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
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    if not args.source:
        raise SystemExit("En az bir --source klasoru gerekli")

    output_dir = Path(args.output_dir)
    data_yaml_path = build_dataset(
        [Path(s) for s in args.source], [Path(h) for h in args.hard_negatives], output_dir
    )
    save_dir = train(data_yaml_path, args.base_weights, args.epochs, args.imgsz, args.device)
    logger.info("Egitim tamamlandi, sonuclar: %s", save_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
