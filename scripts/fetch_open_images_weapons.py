"""Google Open Images V7'den Handgun/Rifle/Shotgun/Knife siniflarinin
goruntu+kutu verisini indirir ve `scripts/train_weapon.py`'nin bekledigi
YOLO formatina (images/+labels/) donusturur.

Neden Open Images: onceki kaynaklarin cogu (Kaggle/Roboflow anonim erisim,
Google Drive akademik linkler) otomatik/komut-satiri erisime kapali --
Open Images'in kutu-etiket CSV'leri ve goruntuleri ise Google Cloud
Storage / herkese acik bir S3 bucket'inda (`s3.amazonaws.com/
open-images-dataset/{split}/{image_id}.jpg`) auth gerektirmeden dogrudan
indirilebiliyor (`curl` ile dogrulandi). CCTV degil, cogunlukla Flickr
kaynakli gercek fotograflar -- ne stok fotograf (Olmos "armas" seti gibi)
ne CGI/render (weapon_detection_v16, Unity gibi) -- bu yuzden mevcut
kaynaklara (agirlikli CCTV/video-kare) cesitlilik katar.

Kutu koordinatlari CSV'de PIKSEL DEGIL, zaten normalize [0,1] araliginda
(XMin/XMax/YMin/YMax) -- goruntu boyutuna ihtiyac yok, dogrudan YOLO
cx/cy/w/h'e cevrilir.

Sinif eslemesi (train_weapon.py CLASS_NAMES: handgun=0, long_gun=1, knife=2):
- Handgun (/m/0gxl3) -> handgun(0)
- Rifle (/m/06c54) ve Shotgun (/m/06nrc) -> long_gun(1) (ikisi de uzun
  namlulu, elle tutulan ates edilen silah; CLAUDE.md'nin long_gun
  tanimiyla ayrim gerektirmiyor)
- Knife (/m/04ctx) -> knife(2)

Boyut (train+val+test birlesik, 2026-12-02 itibariyle): handgun 835 kutu/
656 benzersiz goruntu, rifle 3079 kutu/~2143 goruntu, shotgun 803 kutu/599
goruntu, knife 1163 kutu/836 goruntu (sinifi birden fazla goruntude
cakisabilir) -- toplam 3701 benzersiz goruntu indirilir.

Lisans: Open Images'in kutu-etiketleri Google tarafindan CC BY 4.0
lisanslanir; goruntulerin KENDISI ise Flickr kaynakli ve her biri AYRI
AYRI CC BY 2.0 (atif gerektirir, resmi `oidv7-image-ids-and-rotation.csv`
veya `train-images-boxable-with-rotation.csv` meta verisinde
Author/OriginalURL/License alanlari olarak tutulur). Bu script atif
meta verisini indirmez -- sadece egitim icin goruntu+kutu ceker;
goruntuler yeniden DAGITILACAKSA (ornek: veri setini disari acma) once
atif listesi de alinmali.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

_BBOX_CSV_URLS = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
_S3_IMAGE_BASE = "https://s3.amazonaws.com/open-images-dataset"

# Open Images LabelName (Freebase MID) -> train_weapon.py sinif indeksi.
_LABEL_TO_CLASS = {
    "/m/0gxl3": 0,  # Handgun -> handgun
    "/m/06c54": 1,  # Rifle -> long_gun
    "/m/06nrc": 1,  # Shotgun -> long_gun
    "/m/04ctx": 2,  # Knife -> knife
}


def _download_csv(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)


def _collect_boxes(csv_path: Path) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """Bir split'in bbox CSV'sini okur, bizim siniflarimizla eslesen
    satirlari `image_id -> [(class_id, xmin, xmax, ymin, ymax), ...]`
    sozlugune toplar."""
    boxes_by_image: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            class_id = _LABEL_TO_CLASS.get(row["LabelName"])
            if class_id is None:
                continue
            boxes_by_image[row["ImageID"]].append(
                (
                    class_id,
                    float(row["XMin"]),
                    float(row["XMax"]),
                    float(row["YMin"]),
                    float(row["YMax"]),
                )
            )
    return boxes_by_image


def _boxes_to_yolo_lines(boxes: list[tuple[int, float, float, float, float]]) -> list[str]:
    lines = []
    for class_id, xmin, xmax, ymin, ymax in boxes:
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        w = xmax - xmin
        h = ymax - ymin
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def _download_image(split: str, image_id: str, dest: Path, session: requests.Session) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_S3_IMAGE_BASE}/{split}/{image_id}.jpg"
    resp = session.get(url, timeout=30)
    if resp.status_code != 200:
        logger.warning("Indirilemedi (%d): %s", resp.status_code, url)
        return False
    dest.write_bytes(resp.content)
    return True


def fetch_split(split: str, csv_dir: Path, output_dir: Path, max_workers: int = 16) -> int:
    csv_path = csv_dir / f"{split}-annotations-bbox.csv"
    logger.info("%s split bbox CSV'si indiriliyor/okunuyor...", split)
    _download_csv(_BBOX_CSV_URLS[split], csv_path)
    boxes_by_image = _collect_boxes(csv_path)
    logger.info("%s: %d goruntude ilgili sinif kutusu bulundu", split, len(boxes_by_image))

    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    with requests.Session() as session, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _download_image, split, image_id, images_dir / f"oi_{split}_{image_id}.jpg", session
            ): image_id
            for image_id in boxes_by_image
        }
        for future in as_completed(futures):
            image_id = futures[future]
            if not future.result():
                continue
            lines = _boxes_to_yolo_lines(boxes_by_image[image_id])
            (labels_dir / f"oi_{split}_{image_id}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Open Images V7'den Handgun/Rifle/Shotgun/Knife goruntu+kutu "
            "verisini indirir, train_weapon.py'nin bekledigi YOLO formatina donusturur."
        )
    )
    parser.add_argument("--csv-cache-dir", default="data/raw/open_images_csv_cache")
    parser.add_argument("--output-dir", default="data/raw/weapon_datasets_local/open_images")
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    csv_dir = Path(args.csv_cache_dir)
    output_dir = Path(args.output_dir)

    total = 0
    for split in ("train", "validation", "test"):
        n = fetch_split(split, csv_dir, output_dir, max_workers=args.max_workers)
        logger.info("%s: %d goruntu indirildi", split, n)
        total += n

    logger.info("Toplam: %d goruntu", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
