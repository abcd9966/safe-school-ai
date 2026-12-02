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
- "weapon-detection.v16-remapped...zip": gun/heavy-weapon/knife (CC BY 4.0,
  Roboflow data.yaml'da acikca belirtilmis). **Ilk long_gun kaynagimiz**
  ("heavy-weapon" -> long_gun) ama ornek goruntu 3D render/CGI -- gercek
  fotograf degil, gercekci degerlendirmeden once dogrulanmali.
- "archive (1.zip" (Simuletic Rifle vs Umbrella, kucuk ~122 goruntu): gercek
  fotograf (CCTV balik-gozu lens), rifle/umbrella zor negatif cifti. Zip
  icinde lisans dosyasi yok ama Simuletic markasinin bilinen diger
  projeleri CC BY-NC 4.0 (ticari olmayan) -- aynisi varsayildi.
- Hugging Face `jsalazar/US-Real-time-gun-detection-in-CCTV...` (CC BY-NC
  4.0, acikca belirtilmis): "Mock attack" seti -- gercek bir universitenin
  guvenlik kameralarindan, izin alinarak toplanmis tatbikat goruntusu
  (~5149 kare, 3 kamera). Simdiye kadarki EN GERCEKCI kaynak. "Unity
  synthetic" seti ise ayni depodan, Unity motorunda render edilmis sentetik
  kampus sahnesi (gercek fotograf degil).

Ikisi de (archive 1.zip ve Hugging Face kaynaklari) CC BY-NC 4.0: ticari
kullanim yasak, akademik/arastirma icin serbest -- CLAUDE.md'nin "henuz
prototip asamasindayiz" cercevesiyle uyumlu (Ultralytics'in AGPL-3.0'i icin
yapilan degerlendirmeyle ayni mantik: ticari/kapali kaynak dagitima
gecmeden once yeniden degerlendirilmeli).

- "The Monash Guns Dataset.v2i.yolov8.zip" (Roboflow `arms/
  the-monash-guns-dataset`, CC BY 4.0 acikca belirtilmis): orijinal Monash
  Gun Dataset'in (MIT lisansli ama Google Drive linki olu/erisilemez
  cikti) Roboflow aynasi + CCTV-Gun benchmark'inin referans aldigi UCF
  Crime Scene kareleri (dosya adlarinda "Arrest"/"Robbery"/"Shooting"
  on-eki ile taninir -- gercek suc olayi CCTV goruntusu). 7780 goruntu,
  ama 3582'si yine bildigimiz "armas" stok fotograf kopyasi (dosya-adi
  sezgisiyle atlanir); geri kalan ~4198 goruntu (pistol/CA/CAR/SAR/
  Arrest/Robbery/Shooting on-ekli) yeni ve byuk cogunlukla gercek CCTV
  icerigi.
- HGP.zip (THGP / "Hands Guns and Phones" veri seti, Kaggle
  `mariodurn/hands-guns-and-phones-hgp-dataset`, CC0 kamu malidir):
  TYolov5 makalesinin (temporal YOLOv5, tabanca tespiti) egitim verisi --
  20 atis tatbikati + 20 silahli soygun + 10 telefonla konusma videosundan
  alinmis gercek kareler (stok fotograf/CGI degil). Etiketler zaten YOLO
  formatinda geliyor (phone=0, gun=1, hand=2); sadece "gun" -> handgun(0)
  alinir, "phone"/"hand" kutulari atlanir (phone zaten CLAUDE.md Bolum
  2.1'in sözünü ettigi "karisan nesneler" listesinde -- bu goruntuler
  etiketsiz/zor-negatif olarak kalir, silinmez). Sonuc: 2199 goruntu,
  1090 handgun kutusu, 1133 zor-negatif (sadece phone/hand) goruntu.
- YouTube-GDD.zip (gercek goruntuler) + YouTube-GDD-main.zip (GitHub
  repo kodu; etiketler bu zip'in icinde nested
  `YouTube-GDD_test_labels.zip` olarak bulunur -- klasor adi "test" olsa
  da aslinda butun splitlerin (train/val/test, 5000 goruntunun tamami)
  etiketini icerir, UCAS-GYX/YouTube-GDD deposu Apache-2.0 lisanslidir):
  343 gercek YouTube videosundan 5000 kare, iki sinif person(0)/gun(1);
  sadece "gun" -> handgun(0) alinir, person kutulari atlanir. Sonuc:
  5000 goruntu, 8032 handgun kutusu (video kareleri oldugu icin aynı
  silahin ardisik karelerde tekrar tekrar etiketlenmesinden kaynakli
  yuksek kutu/goruntu orani), 48 zor-negatif goruntu.

HGP + YouTube-GDD birlikte 9122 yeni gercek (stok fotograf/CGI olmayan)
handgun kutusu katar -- 150-epoch egitimin handgun recall darbogazini
hedefleyen en buyuk tek katki (bkz. README.md "test seti sonuçları").

Ucunde de, zaten sahip oldugumuz dusuk kaliteli "armas" (Olmos stok
fotograf) goruntulerinin Roboflow tarafindan yeniden islenmis/augment
edilmis kopyalari dosya adinda "armas" geciyor; bunlar dosya-adi
sezgisiyle ATLANIR (ayni kalitesiz veriyi cogaltmamak icin).
"""

from __future__ import annotations

import argparse
import io
import logging
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)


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


def _voc_xml_to_yolo_lines(xml_text: str, class_name_map: dict[str, int]) -> list[str]:
    """Pascal VOC XML -> YOLO txt satirlari. `class_name_map` kucuk/buyuk
    harf farkini gormez (kaynaklar arasinda "Handgun" / "pistol" gibi farkli
    adlandirmalar oluyor); taninmayan sinif adlari atlanir."""
    root = ET.fromstring(xml_text)
    size = root.find("size")
    width = float(size.find("width").text)
    height = float(size.find("height").text)

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        class_id = class_name_map.get(name)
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


def _import_voc_zip(
    zip_path: Path,
    image_dir_filter: str,
    class_name_map: dict[str, int],
    output_dir: Path,
    source_tag: str,
) -> int:
    """Goruntu+XML ciftlerinin AYNI klasorde (ornek: CVAT/LabelImg disa
    aktarimi) bulundugu bir zip'i isler; `_import_yolo_zip`'den farkli
    olarak etiketler ayri bir labels/ klasorunde degil, goruntuyle ayni
    yerde ve Pascal VOC formatindadir."""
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
            if image_dir_filter in n
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
            and not _is_known_duplicate(n)
        ]
        xml_by_stem = {
            Path(n).stem: n
            for n in all_names
            if image_dir_filter in n and n.endswith(".xml")
        }
        for image_name in image_names:
            xml_name = xml_by_stem.get(Path(image_name).stem)
            if xml_name is None:
                continue
            xml_text = zf.read(xml_name).decode("utf-8", errors="replace")
            lines = _voc_xml_to_yolo_lines(xml_text, class_name_map)

            dest_name = f"{source_tag}_{Path(image_name).name}"
            (images_dir / dest_name).write_bytes(zf.read(image_name))
            (labels_dir / f"{Path(dest_name).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            count += 1
    return count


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


def import_weapon_detection_v16(zip_path: Path, output_dir: Path) -> int:
    """weapon-detection.v16-remapped...zip: gun=0, heavy-weapon=1, knife=2
    -- siniflarimizla ayni sirada (handgun=0, long_gun=1, knife=2). Ilk
    long_gun kaynagimiz, ama ornekler 3D render/CGI (gercek fotograf degil)."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="/images/",
        label_prefix_filter="/labels/",
        class_map={0: 0, 1: 1, 2: 2},
        output_dir=output_dir,
        source_tag="wdv16",
    )


def import_simuletic_umbrella(zip_path: Path, output_dir: Path) -> int:
    """archive (1.zip (Simuletic Rifle vs Umbrella): person=0, weapon=1,
    umbrella=2. Yalnizca "weapon" kutusu long_gun'a eslenir; sadece semsiye
    iceren goruntuler boylece etiketsiz (zor negatif arka plan) kalir."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="Simuletic_Weapon_Umbrella_Dataset/images/",
        label_prefix_filter="Simuletic_Weapon_Umbrella_Dataset/labels/",
        class_map={1: 1},
        output_dir=output_dir,
        source_tag="simuletic",
    )


def import_hf_mock_attack(zip_path: Path, output_dir: Path) -> int:
    """weapons_images_2fps.zip (Hugging Face, jsalazar/US-Real-time-gun-
    detection-in-CCTV...): gercek bir universitenin guvenlik kameralarindan,
    izinli "sahte saldiri" tatbikatiyla toplanmis CCTV goruntusu (3 kamera,
    ~5149 kare). Sinif adlari: Handgun, Short_rifle, Knife. CC BY-NC 4.0
    (ticari olmayan) -- bkz. modul docstring."""
    return _import_voc_zip(
        zip_path,
        image_dir_filter="Images/",
        class_name_map={"handgun": 0, "short_rifle": 1, "knife": 2},
        output_dir=output_dir,
        source_tag="mockattack",
    )


def import_hf_unity_synthetic(zip_path: Path, output_dir: Path) -> int:
    """Unity/split-*.zip (ayni Hugging Face deposu): Unity motorunda render
    edilmis sentetik sahne (okul benzeri bir kampus + yurutulen karakterler).
    Sinif adlari: Handgun, Rifle. CC BY-NC 4.0. Gercek fotograf degil --
    3D render, gercekci degerlendirmeden once dogrulanmali."""
    return _import_voc_zip(
        zip_path,
        image_dir_filter="",
        class_name_map={"handgun": 0, "rifle": 1},
        output_dir=output_dir,
        source_tag="unity",
    )


def import_monash_guns(zip_path: Path, output_dir: Path) -> int:
    """The Monash Guns Dataset.v2i.yolov8.zip (Roboflow, CC BY 4.0): tek
    sinif "pistol" -> handgun(0). "armas" on-ekli goruntuler (bilinen stok
    fotograf kopyasi) dosya-adi sezgisiyle atlanir; geri kalan (pistol/CA/
    CAR/SAR/Arrest/Robbery/Shooting on-ekli) gercek CCTV/suc-olayi
    goruntusudur."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="/images/",
        label_prefix_filter="/labels/",
        class_map={0: 0},
        output_dir=output_dir,
        source_tag="monash",
    )


def import_hgp(zip_path: Path, output_dir: Path) -> int:
    """HGP.zip (THGP/Hands-Guns-Phones, Kaggle, CC0): train2017+val2017
    birlestirilir. Etiketler zaten YOLO formatinda (phone=0, gun=1, hand=2);
    sadece gun -> handgun(0) alinir, phone/hand satirlari atlanir (phone-
    only goruntuler boylece zor-negatif olarak etiketsiz kalir)."""
    return _import_yolo_zip(
        zip_path,
        image_prefix_filter="HGP/images/",
        label_prefix_filter="HGP/labels/",
        class_map={1: 0},
        output_dir=output_dir,
        source_tag="hgp",
    )


def import_youtube_gdd(images_zip_path: Path, repo_zip_path: Path, output_dir: Path) -> int:
    """YouTube-GDD.zip (goruntuler) + YouTube-GDD-main.zip (GitHub repo kodu;
    icinde nested `YouTube-GDD_test_labels.zip` olarak etiketler var -- ismi
    yaniltici, aslinda butun splitlerin etiketini icerir). Apache-2.0. Sinif
    person(0)/gun(1); sadece gun -> handgun(0) alinir, person atlanir."""
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(repo_zip_path) as repo_zf:
        inner_bytes = repo_zf.read(
            "YouTube-GDD-main/YouTube-GDD_test_labels.zip"
        )
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as label_zf:
        label_by_stem = {
            Path(n).stem: label_zf.read(n)
            for n in label_zf.namelist()
            if n.endswith(".txt")
        }

    count = 0
    with zipfile.ZipFile(images_zip_path) as zf:
        image_names = [
            n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        for image_name in image_names:
            label_bytes = label_by_stem.get(Path(image_name).stem)
            if label_bytes is None:
                continue
            label_text = label_bytes.decode("utf-8", errors="replace")
            remapped = _remap_label_text(label_text, {1: 0})

            dest_name = f"ytgdd_{Path(image_name).name}"
            (images_dir / dest_name).write_bytes(zf.read(image_name))
            (labels_dir / f"{Path(dest_name).stem}.txt").write_text(
                remapped, encoding="utf-8"
            )
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Elle indirilen (Kaggle/Roboflow) silah veri seti zip'lerini "
            "train_weapon.py'nin bekledigi YOLO formatina donusturur."
        )
    )
    parser.add_argument("--input-dir", required=True, help="Zip dosyalarinin bulundugu klasor")
    parser.add_argument(
        "--hf-dir",
        default=None,
        help=(
            "weapons_images_2fps.zip ve Unity/split-*.zip'in bulundugu klasor "
            "(scripts/fetch_weapon_datasets.py gibi Hugging Face'ten indirilenler); "
            "verilmezse Hugging Face kaynaklari atlanir"
        ),
    )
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

    n_wdv16 = import_weapon_detection_v16(
        input_dir / "weapon-detection.v16-remapped-train-80-val-20.yolov8.zip",
        output_dir / "weapon_detection_v16",
    )
    logger.info("weapon_detection_v16: %d goruntu (armas kopyalari haric)", n_wdv16)

    n_simuletic = import_simuletic_umbrella(
        input_dir / "archive (1.zip", output_dir / "simuletic_umbrella"
    )
    logger.info("simuletic_umbrella: %d goruntu", n_simuletic)

    total = n_combined + n_gkyolo + n_cctv + n_wdv16 + n_simuletic

    if args.hf_dir:
        hf_dir = Path(args.hf_dir)
        n_mockattack = import_hf_mock_attack(
            hf_dir / "weapons_images_2fps.zip", output_dir / "hf_mock_attack"
        )
        logger.info("hf_mock_attack: %d goruntu", n_mockattack)
        total += n_mockattack

        for split_name in ("split-500", "split-1000", "split-2500"):
            zip_path = hf_dir / f"unity_{split_name}.zip"
            if not zip_path.exists():
                continue
            n_unity = import_hf_unity_synthetic(
                zip_path, output_dir / f"hf_unity_{split_name}"
            )
            logger.info("hf_unity_%s: %d goruntu", split_name, n_unity)
            total += n_unity

    logger.info("Toplam: %d goruntu", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
