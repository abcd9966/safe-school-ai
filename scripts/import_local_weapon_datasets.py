"""Kullanicinin elle indirdigi (Kaggle/Roboflow) silah veri seti zip'lerini
`scripts/train_weapon.py`'nin bekledigi YOLO formatina (images/+labels/)
donusturur. `scripts/fetch_weapon_datasets.py`'den farki: ag erisimi
gerektirmez, yerel zip dosyalarini isler.

Her kaynak ayri bir fonksiyondur; hangi kaynaklarin neden DAHIL EDILMEDIGI
asagida belgelenir (CLAUDE.md: "her birinin lisansi kullanmadan once kontrol
edilir"):

- "Gunmen Dataset" (archive (2)/(6).zip): lisans beyani yok VE baglam uyumsuz
  (askeri tatbikat fotograflari, okul bahcesi degil) VE sinif tek "Gun"
  (handgun/long_gun ayrimi yok). Dahil edilmedi.
- archive (3).zip (CVAT, ~10 goruntu): lisans beyani yok, boyut cok kucuk.
  Dahil edilmedi.
- archive (5).zip (Sohas, VOC format): zaten sahip oldugumuz
  Sohas_weapon-Detection-YOLOv5 setinin (5859 goruntu) bir alt kumesi
  (1472 goruntu) -- deger katmiyor. Dahil edilmedi.
- archive (7).zip (Handgun_vs_BagOfChips): kucuk ve degerli (zor negatif)
  ama lisans beyani yok. Dahil edilmedi; lisans teyit edilirse eklenebilir.
- Guns-Dataset-master.zip: GPL-3.0 lisansli (veri seti icin alisilmadik ve
  egitilmis model agirliklarina hangi haklarin gececi belirsiz) VE standart
  YOLO disi (piksel koordinatli) etiket formati. Dahil edilmedi.

Dahil edilenler (CC BY 4.0 teyit edilen veya Roboflow'un genel genel
projeler icin varsayilan lisansi -- acikca farkli belirtilmedigi surece):
- archive (1).zip ("combined_gunsnknifes"): pistol/knife, YOLO.
- archive (4).zip ("guns-knives-yolo" alt klasoru): knife/pistol, YOLO.
- "CCTV Gun.v2i.yolov8.zip": tek "gun" sinifi (CC BY 4.0, Roboflow
  data.yaml'da acikca belirtilmis).

Ucunde de, zaten sahip oldugumuz dusuk kaliteli "armas" (Olmos stok
fotograf) goruntulerinin Roboflow tarafindan yeniden islenmis/augment
edilmis kopyalari dosya adinda "armas" geciyor; bunlar dosya-adi
sezgisiyle ATLANIR (ayni kalitesiz veriyi cogaltmamak icin).
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

# Bizim semamiz: handgun=0, long_gun=1, knife=2 (scripts/train_weapon.py CLASS_NAMES)
_PISTOL_KNIFE_ORDER = {"pistol": 0, "knife": 2}


def _is_known_duplicate(name: str) -> bool:
    """Zaten sahip oldugumuz dusuk kaliteli stok fotograflarin (Olmos
    "armas" seti) yeniden islenmis kopyalarini dosya adindan tanir."""
    lower = name.lower()
    return "armas" in lower


def _remap_line(line: str, class_map: dict[int, int]) -> str | None:
    parts = line.split()
    if not parts:
        return None
    original_class = int(parts[0])
    mapped = class_map.get(original_class)
    if mapped is None:
        return None
    return " ".join([str(mapped), *parts[1:]])


def _remap_label_text(raw_text: str, class_map: dict[int, int]) -> str:
    lines = [
        remapped
        for line in raw_text.splitlines()
        if line.strip() and (remapped := _remap_line(line, class_map)) is not None
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _import_yolo_zip(
    zip_path: Path,
    image_prefix_filter: str,
    label_prefix_filter: str,
    class_map: dict[int, int],
    output_dir: Path,
    source_tag: str,
) -> int:
    """Bir YOLO-formatli zip'in (images/.../*.jpg + labels/.../*.txt) tum
    split'lerini tek bir images/+labels/ cifte toplar, sinif indekslerini
    bizim semamiza cevirir, "armas" kopyalarini atlar."""
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        all_names = zf.namelist()
        image_names = [
            n
            for n in all_names
            if image_prefix_filter in n
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
            and not _is_known_duplicate(n)
        ]
        # Etiket dosyalarini tek seferde (stem -> path) sozlugune indeksler;
        # her goruntu icin zf.namelist()'i yeniden taramak (O(n*m)) buyuk
        # zip'lerde (ornek: CCTV Gun, ~70000 girdi) pratikte kullanilamaz
        # yavasliga yol aciyordu.
        label_by_stem = {
            Path(n).stem: n
            for n in all_names
            if label_prefix_filter in n and n.endswith(".txt")
        }
        for image_name in image_names:
            label_name = label_by_stem.get(Path(image_name).stem)
            if label_name is None:
                continue
            label_text = zf.read(label_name).decode("utf-8", errors="replace")
            remapped = _remap_label_text(label_text, class_map)

            dest_name = f"{source_tag}_{Path(image_name).name}"
            (images_dir / dest_name).write_bytes(zf.read(image_name))
            (labels_dir / f"{Path(dest_name).stem}.txt").write_text(
                remapped, encoding="utf-8"
            )
            count += 1
    return count


def import_combined_gunsnknifes(zip_path: Path, output_dir: Path) -> int:
    """archive (1).zip: combined_gunsnknifes/{split}/images,labels; pistol=0, knife=1."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="/images/",
        label_prefix_filter="/labels/",
        class_map={0: 0, 1: 2},  # pistol->handgun(0), knife->knife(2)
        output_dir=output_dir,
        source_tag="combined",
    )


def import_guns_knives_yolo(zip_path: Path, output_dir: Path) -> int:
    """archive (4).zip: guns-knives-yolo/.../{split}/images,labels; knife=0, pistol=1."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="guns-knives-yolo/guns-knives-yolo/",
        label_prefix_filter="guns-knives-yolo/guns-knives-yolo/",
        class_map={0: 2, 1: 0},  # knife->knife(2), pistol->handgun(0)
        output_dir=output_dir,
        source_tag="gkyolo",
    )


def import_cctv_gun(zip_path: Path, output_dir: Path) -> int:
    """CCTV Gun.v2i.yolov8.zip: tek sinif "0" (generic gun) -> handgun(0).

    CLAUDE.md'nin WEAPON icin istedigi handgun/long_gun ayrimi bu kaynakta
    yok; projenin adi ve ornek goruntuler agirlikli olarak tabanca
    gosterdigi icin handgun'a eslenir (kesin degil -- uzun namlulu bir
    silah bu sinifa yanlis dusebilir)."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="/images/",
        label_prefix_filter="/labels/",
        class_map={0: 0},
        output_dir=output_dir,
        source_tag="cctvgun",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Elle indirilen (Kaggle/Roboflow) silah veri seti zip'lerini "
            "train_weapon.py'nin bekledigi YOLO formatina donusturur."
        )
    )
    parser.add_argument("--input-dir", required=True, help="Zip dosyalarinin bulundugu klasor")
    parser.add_argument("--output-dir", default="data/raw/weapon_datasets_local")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    n_combined = import_combined_gunsnknifes(
        input_dir / "archive (1).zip", output_dir / "combined_gunsnknifes"
    )
    logger.info("combined_gunsnknifes: %d goruntu (armas kopyalari haric)", n_combined)

    n_gkyolo = import_guns_knives_yolo(
        input_dir / "archive (4).zip", output_dir / "guns_knives_yolo"
    )
    logger.info("guns_knives_yolo: %d goruntu (armas kopyalari haric)", n_gkyolo)

    n_cctv = import_cctv_gun(input_dir / "CCTV Gun.v2i.yolov8.zip", output_dir / "cctv_gun")
    logger.info("cctv_gun: %d goruntu (armas kopyalari haric)", n_cctv)

    logger.info("Toplam: %d goruntu", n_combined + n_gkyolo + n_cctv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
