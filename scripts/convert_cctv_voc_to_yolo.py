"""CCTV silah veri setini (Pascal VOC) YOLO formatina cevirir.

Kaynak: jsalazar 'US Real-time gun detection in CCTV' (weapons_images_2fps.zip),
gercek CCTV kareleri (1920x1080) + her kare icin VOC XML. Bu, mevcut katalog
agirlikli egitim setinin eksik oldugu DAGITIM-ORTAMI (uzak/kucuk nesne) verisidir
(bkz. PROFILE_RTX3050.md: model katalogda iyi, sahada zayif).

Cikti: YOLO detection formati (images/ + labels/), train_weapon.py'ye --source
olarak verilebilir. Sinif eslemesi mevcut semaya uyar:
    Handgun -> 0 (handgun), Short_rifle -> 1 (long_gun), Knife -> 2 (knife)
Nesnesiz (bos) CCTV kareleri bos etiketle yazilir: dagitim-ortaminda dogal
arka plan/zor negatif (model normal sahnelerde silah gormemeyi ogrenir).

Ornek:
    python scripts/convert_cctv_voc_to_yolo.py \\
        --zip data/raw/cctv_guns/weapons_images_2fps.zip \\
        --output data/raw/cctv_guns_yolo
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

_CLASS_MAP = {"Handgun": 0, "Short_rifle": 1, "Knife": 2}


def _convert_xml(xml_bytes: bytes) -> tuple[str, list[str]] | None:
    """VOC XML'i (dosya_koku, yolo_satirlari) olarak doner; parse hatasinda None."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None

    size = root.find("size")
    if size is None:
        return None
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return None

    stem = root.findtext("filename", "").strip()
    lines: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        cls = _CLASS_MAP.get(name)
        if cls is None:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        # VOC piksel -> YOLO normalize merkez+boyut; sinirlar [0,1]'e kirpilir
        cx = max(0.0, min(1.0, (xmin + xmax) / 2 / width))
        cy = max(0.0, min(1.0, (ymin + ymax) / 2 / height))
        bw = max(0.0, min(1.0, (xmax - xmin) / width))
        bh = max(0.0, min(1.0, (ymax - ymin) / height))
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return stem, lines


def main() -> None:
    parser = argparse.ArgumentParser(description="CCTV VOC -> YOLO donusturucu")
    parser.add_argument("--zip", required=True, help="weapons_images_2fps.zip yolu")
    parser.add_argument("--output", required=True, help="YOLO cikti klasoru")
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        default=True,
        help="Nesnesiz kareleri de yaz (dagitim-ortami arka plani/zor negatif)",
    )
    args = parser.parse_args()

    out = Path(args.output)
    img_dir = out / "images"
    lbl_dir = out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    empty = 0
    objects = 0
    with zipfile.ZipFile(args.zip) as zf:
        names = {n for n in zf.namelist() if not n.endswith("/")}
        xmls = sorted(n for n in names if n.lower().endswith(".xml"))
        for xml_name in xmls:
            result = _convert_xml(zf.read(xml_name))
            if result is None:
                continue
            stem, lines = result
            # Ilgili goruntuyu zip icinde bul (ayni kok, .jpg/.jpeg/.png)
            base = xml_name.rsplit(".", 1)[0]
            image_member = next(
                (base + ext for ext in (".jpg", ".jpeg", ".png") if base + ext in names),
                None,
            )
            if image_member is None:
                continue
            if not lines and not args.keep_empty:
                continue

            out_stem = Path(stem).name or Path(base).name
            ext = Path(image_member).suffix
            (img_dir / f"{out_stem}{ext}").write_bytes(zf.read(image_member))
            (lbl_dir / f"{out_stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            written += 1
            objects += len(lines)
            if not lines:
                empty += 1

    print(f"Yazilan goruntu: {written} (bos/arka plan: {empty}) | toplam nesne: {objects}")
    print(f"Cikti: {out}  (train_weapon.py --source {out})")


if __name__ == "__main__":
    main()
