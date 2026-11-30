"""FASDD'nin tam paketinden (CV+UAV birlesik indirilen `FASDD.zip`, bkz.
https://doi.org/10.57760/sciencedb.j00104.00103) yalnizca **FASDD_CV** (yer
kamerasi) alt kumesini `scripts/train_smoke_fire.py`'nin bekledigi YOLO
formatina (images/+labels/) aktarir.

FASDD_UAV (drone) goruntuleri BILEREK DISLANIR: SAFE SCHOOL AI'nin kamerasi
okul bahcesinde yer seviyesindedir, drone acisi/mesafe karakteristigi
(SMOKE_FIRE'in gercek dagitim senaryosundan) farklidir.

FASDD'nin kendi YOLO etiketleri `fire=0, smoke=1` sirasindadir (bkz.
`annotations/COCO/Annotations/train.json` categories alani); bizim
semamiz (`train_smoke_fire.py` CLASS_NAMES) `smoke=0, fire=1` -- bu yuzden
sinif indeksleri yer degistirilerek donusturulur.

Lisans: FASDD makalesi (Wang ve ark., 2025, Geo-spatial Information
Science) acik erisimli olarak yayinlanmistir; kullanirken atif gerekir
(bkz. README.md "Veri kaynaklari ve lisanslar").
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

# train_smoke_fire.py CLASS_NAMES = ["smoke", "fire"] -- FASDD'nin fire=0/smoke=1
# sirasini bizim smoke=0/fire=1 semamiza cevirir.
_FASDD_TO_OUR_CLASS = {0: 1, 1: 0}


def _remap_fasdd_line(line: str) -> str | None:
    parts = line.split()
    if not parts:
        return None
    mapped = _FASDD_TO_OUR_CLASS.get(int(parts[0]))
    if mapped is None:
        return None
    return " ".join([str(mapped), *parts[1:]])


def _remap_fasdd_label_text(raw_text: str) -> str:
    lines = [
        remapped
        for line in raw_text.splitlines()
        if line.strip() and (remapped := _remap_fasdd_line(line)) is not None
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def import_fasdd_cv(zip_path: Path, output_dir: Path) -> int:
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        all_names = zf.namelist()
        cv_images = [
            n
            for n in all_names
            if n.startswith("images/")
            and "_CV" in n
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        label_by_stem = {
            Path(n).stem: n
            for n in all_names
            if n.startswith("annotations/YOLO/labels/") and n.endswith(".txt")
        }

        for image_name in cv_images:
            dest_name = image_name.split("/")[-1]
            (images_dir / dest_name).write_bytes(zf.read(image_name))

            label_name = label_by_stem.get(Path(image_name).stem)
            raw_text = zf.read(label_name).decode("utf-8", errors="replace") if label_name else ""
            (labels_dir / f"{Path(dest_name).stem}.txt").write_text(
                _remap_fasdd_label_text(raw_text), encoding="utf-8"
            )
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FASDD.zip icinden yalnizca FASDD_CV alt kumesini YOLO formatina aktarir."
    )
    parser.add_argument("--zip-path", required=True, help="Indirilen FASDD.zip'in tam yolu")
    parser.add_argument("--output-dir", default="data/raw/smoke_fire_datasets/fasdd_cv")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    count = import_fasdd_cv(Path(args.zip_path), Path(args.output_dir))
    logger.info("FASDD_CV aktarildi: %d goruntu -> %s", count, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
