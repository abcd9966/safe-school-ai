"""ari-dasci/OD-WeaponDetection deposundan (Granada Universitesi, CLAUDE.md
Bolum 2.1'de adi gecen Olmos ve ark. + Sohas veri setleri) gercek
goruntu+etiket verisini indirir ve `scripts/train_weapon.py`'nin bekledigi
YOLO formatina (images/+labels/) donusturur.

Uc alt kume indirilir:
- "Pistol detection" (Olmos ve ark., handgun): Pascal VOC XML, STOK FOTOGRAF
  agirlikli (bkz. README "Bilinen sinirlamalar" -- dusuk kalite, gercekci
  CCTV verisiyle degistirilmeden guvenilmemeli).
- "Knife_detection": Pascal VOC XML, gercek fotograflar.
- "Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5":
  zaten YOLO formatinda, gercek CCTV goruntusu + zor negatif nesneler
  (telefon, banknot, kart) ayni goruntulerde.

Lisans: CC BY-SA 4.0 (ari-dasci/OD-WeaponDetection/License.md). Atif
zorunlu -- bkz. README.md "Veri kaynaklari ve lisanslar" bolumu.

Sohas'taki zor-negatif nesne kutulari (smartphone/monedero/billete/tarjeta)
bilerek DUSURULUR (sadece pistol/knife kutulari YOLO etiketine yazilir);
boylece bu goruntuler, CLAUDE.md'nin istedigi "confuser nesne iceren ama
silah etiketi olmayan" zor negatif ornekleri haline gelir.
"""

from __future__ import annotations

import argparse
import logging
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)

REPO = "ari-dasci/OD-WeaponDetection"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/master"
API_BASE = f"https://api.github.com/repos/{REPO}"

# VOC sinif adi -> train_weapon.py CLASS_NAMES indeksi (handgun, long_gun, knife)
_VOC_CLASS_TO_ID = {"pistol": 0, "handgun": 0, "knife": 2}
# Sohas'in YOLO sinif indeksleri (dataset.yaml): 0 pistol, 2 knife; digerleri
# (1 smartphone, 3 monedero, 4 billete, 5 tarjeta) zor-negatif nesnelerdir,
# etikete DAHIL EDILMEZ (bkz. modul docstring).
_SOHAS_CLASS_TO_ID = {0: 0, 2: 2}


def _download(path: str, dest: Path, session: requests.Session) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    url = f"{RAW_BASE}/{requests.utils.quote(path)}"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def _download_dir(repo_path: str, dest_dir: Path, max_workers: int = 16) -> list[Path]:
    """Bir klasordeki tum dosyalari (sayfalama ile >1000 destekli) paralel indirir."""
    entries = _list_dir_paginated(repo_path)
    downloaded: list[Path] = []
    with requests.Session() as session, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {}
        for entry in entries:
            if entry["type"] != "file":
                continue
            dest = dest_dir / entry["name"]
            futures[pool.submit(_download, entry["path"], dest, session)] = dest
        for future in as_completed(futures):
            future.result()
            downloaded.append(futures[future])
    return downloaded


def _list_dir_paginated(path: str) -> list[dict]:
    """GitHub Contents API tek klasorde ~1000 girdi civarinda kesebiliyor;
    bu yuzden git trees API'sini o klasorun SHA'si uzerinden kullanarak
    tam listeyi alir."""
    parent = "/".join(path.split("/")[:-1])
    name = path.split("/")[-1]
    parent_entries = requests.get(
        f"{API_BASE}/contents/{requests.utils.quote(parent)}" if parent else f"{API_BASE}/contents",
        timeout=30,
    ).json()
    target = next(e for e in parent_entries if e["name"] == name)
    tree_resp = requests.get(target["git_url"], timeout=30).json()
    return [
        {
            "name": item["path"],
            "path": f"{path}/{item['path']}",
            "type": "file" if item["type"] == "blob" else "dir",
        }
        for item in tree_resp["tree"]
    ]


def _voc_to_yolo_lines(xml_path: Path) -> list[str] | None:
    """Pascal VOC XML -> YOLO txt satirlari. Sinifi taninmayan (handgun/knife
    disi) kutular atlanir; hic taninan kutu yoksa bos liste (arka plan)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    width = float(size.find("width").text)
    height = float(size.find("height").text)

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        class_id = _VOC_CLASS_TO_ID.get(name)
        if class_id is None:
            continue
        box = obj.find("bndbox")
        xmin, ymin, xmax, ymax = (
            float(box.find(tag).text) for tag in ("xmin", "ymin", "xmax", "ymax")
        )
        cx = ((xmin + xmax) / 2) / width
        cy = ((ymin + ymax) / 2) / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def fetch_pistol_detection(output_dir: Path) -> int:
    """Olmos ve ark. handgun veri seti (STOK FOTOGRAF agirlikli -- bkz.
    README 'Bilinen sinirlamalar')."""
    images_dir = output_dir / "pistol_detection" / "images"
    xmls_dir = output_dir / "pistol_detection" / "xmls_tmp"
    labels_dir = output_dir / "pistol_detection" / "labels"
    logger.info("Pistol detection (handgun) indiriliyor...")
    _download_dir("Pistol detection/Weapons", images_dir)
    _download_dir("Pistol detection/xmls", xmls_dir)
    return _convert_voc_labels(xmls_dir, labels_dir)


def fetch_knife_detection(output_dir: Path) -> int:
    images_dir = output_dir / "knife_detection" / "images"
    xmls_dir = output_dir / "knife_detection" / "xmls_tmp"
    labels_dir = output_dir / "knife_detection" / "labels"
    logger.info("Knife_detection indiriliyor...")
    _download_dir("Knife_detection/Images", images_dir)
    _download_dir("Knife_detection/annotations", xmls_dir)
    return _convert_voc_labels(xmls_dir, labels_dir)


def _convert_voc_labels(xmls_dir: Path, labels_dir: Path) -> int:
    labels_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for xml_path in sorted(xmls_dir.glob("*.xml")):
        lines = _voc_to_yolo_lines(xml_path)
        (labels_dir / f"{xml_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        count += 1
    return count


def _remap_sohas_label_line(line: str) -> str | None:
    """Sohas'in YOLO sinif indeksini bizim semamiza (handgun=0, knife=2) cevirir.
    Zor-negatif nesneler (smartphone/monedero/billete/tarjeta) icin None doner
    -- bu kutu etikete YAZILMAZ (goruntu, confuser-nesne-var-ama-silah-yok
    zor negatif ornegi olarak kalir)."""
    parts = line.split()
    sohas_class = int(parts[0])
    mapped = _SOHAS_CLASS_TO_ID.get(sohas_class)
    if mapped is None:
        return None
    return " ".join([str(mapped), *parts[1:]])


def _remap_sohas_label_file(raw_text: str) -> str:
    lines = []
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        mapped_line = _remap_sohas_label_line(line)
        if mapped_line is not None:
            lines.append(mapped_line)
    return "\n".join(lines) + ("\n" if lines else "")


def fetch_sohas(output_dir: Path) -> int:
    """Gercek CCTV goruntusu + zor negatif nesneler (CLAUDE.md'nin istedigi
    confuser nesneler ayni goruntulerde zaten var)."""
    base = "Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5/obj_train_data"
    images_dir = output_dir / "sohas" / "images"
    raw_labels_dir = output_dir / "sohas" / "labels_raw"
    labels_dir = output_dir / "sohas" / "labels"
    logger.info("Sohas (gercek CCTV goruntusu) indiriliyor...")
    for split in ("train", "test"):
        _download_dir(f"{base}/images/{split}", images_dir / split)
        _download_dir(f"{base}/labels/{split}", raw_labels_dir / split)

    count = 0
    for split in ("train", "test"):
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
        for raw_label in sorted((raw_labels_dir / split).glob("*.txt")):
            remapped = _remap_sohas_label_file(raw_label.read_text(encoding="utf-8"))
            (labels_dir / split / raw_label.name).write_text(remapped, encoding="utf-8")
            count += 1
    return count


def flatten_split(output_dir: Path) -> tuple[Path, Path]:
    """`train_weapon.py --source` tek bir images/+labels/ cifti bekler;
    sohas'in train/test alt klasorlerini tek bir sete duzlestirir."""
    images_dir = output_dir / "sohas" / "images"
    labels_dir = output_dir / "sohas" / "labels"
    flat_images = output_dir / "sohas_flat" / "images"
    flat_labels = output_dir / "sohas_flat" / "labels"
    flat_images.mkdir(parents=True, exist_ok=True)
    flat_labels.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        for image_path in (images_dir / split).glob("*"):
            target = flat_images / f"{split}_{image_path.name}"
            if not target.exists():
                target.write_bytes(image_path.read_bytes())
        for label_path in (labels_dir / split).glob("*.txt"):
            target = flat_labels / f"{split}_{label_path.name}"
            if not target.exists():
                target.write_bytes(label_path.read_bytes())
    return flat_images, flat_labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ari-dasci/OD-WeaponDetection'dan gercek silah veri setlerini indirir "
            "ve train_weapon.py'nin bekledigi YOLO formatina donusturur."
        )
    )
    parser.add_argument("--output-dir", default="data/raw/weapon_datasets")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    output_dir = Path(args.output_dir)
    n_pistol = fetch_pistol_detection(output_dir)
    n_knife = fetch_knife_detection(output_dir)
    n_sohas = fetch_sohas(output_dir)
    flatten_split(output_dir)

    logger.info(
        "Tamamlandi: pistol=%d, knife=%d, sohas=%d etiket dosyasi", n_pistol, n_knife, n_sohas
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
