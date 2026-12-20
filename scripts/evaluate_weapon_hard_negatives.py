"""WEAPON modulu zor negatif degerlendirmesi (CLAUDE.md Bolum 2.1).

CLAUDE.md 2.1: "Zor negatifler zorunlu: telefon, semsiye, sopa, matara,
kalem kutusu, oyuncak tabancayi elinde tutan kisiler. Model bunlarla da test
edilmeden sahaya cikmaz." ve hedef: yanlis alarm <= 1 / kamera-gun.

Bu script, uretimdeki yolu BIREBIR yansitir:
    poz tespiti -> el kirpintilari (extract_hand_crops) -> weapon dedektoru.
Verilen klasordeki TUM goruntuler negatiftir (silah yoktur); bu yuzden weapon
modelinin urettigi HER tespit bir YANLIS POZITIF'tir.

En onemli cikti conf-esik taramasidir: hangi guven esiginde zor negatif yanlis
alarm orani kabul edilebilir seviyeye (ideal olarak 0) iner. Secilen esik sonra
configs'e (`detectors.weapon.conf`) yazilabilir.

Klasor yapisi (opsiyonel alt klasorler kategori sayilir):
    hard_negatives/
        phone/ *.jpg
        umbrella/ *.jpg
        toy_gun/ *.jpg

Ornek:
    python scripts/evaluate_weapon_hard_negatives.py \\
        --images data/hard_negatives --device cuda \\
        --pose-weights yolo11n-pose.pt \\
        --weapon-weights runs/weapon/weapon_m/weights/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from safeschool.vision.hand_crops import HandCrop, extract_hand_crops
from safeschool.vision.pose_detector import PoseDetector
from safeschool.vision.weapon_detector import YoloWeaponDetector

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_DEFAULT_THRESHOLDS = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8)


@dataclass
class ImageResult:
    """Tek bir zor negatif goruntunun sonucu. `detections`, bu goruntunun
    tum el kirpintilarinda weapon modelinin urettigi (label, conf) ciftleri;
    hepsi tanim geregi yanlis pozitiftir."""

    category: str
    n_persons: int
    n_crops: int
    detections: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class ThresholdSummary:
    threshold: float
    fp_images: int
    fp_crops: int
    per_class: Counter[str]
    per_category_fp_images: Counter[str]


def aggregate_at_threshold(results: list[ImageResult], threshold: float) -> ThresholdSummary:
    """Verilen conf esiginde yanlis pozitifleri sayar (saf fonksiyon, testlenebilir).

    Bir goruntu, esigi gecen en az bir tespit varsa "yanlis pozitif goruntu"
    sayilir (operatore giden alarm goruntu/kisi bazindadir)."""
    fp_images = 0
    fp_crops = 0
    per_class: Counter[str] = Counter()
    per_category: Counter[str] = Counter()
    for result in results:
        hits = [(label, conf) for label, conf in result.detections if conf >= threshold]
        if hits:
            fp_images += 1
            per_category[result.category] += 1
            fp_crops += len(hits)
            for label, _ in hits:
                per_class[label] += 1
    return ThresholdSummary(
        threshold=threshold,
        fp_images=fp_images,
        fp_crops=fp_crops,
        per_class=per_class,
        per_category_fp_images=per_category,
    )


def annotate_frame(
    frame: cv2.typing.MatLike,
    fired: list[tuple[HandCrop, str, float]],
    all_crops: list[HandCrop],
) -> cv2.typing.MatLike:
    """Tespit kutularini kare uzerine cizer (yeni bir kopyaya).

    - Tum el kirpintilari ince gri kutu (modelin baktigi bolge).
    - Yanlis alarm ureten kirpintilar kalin kirmizi kutu + etiket/guven.
    """
    annotated = frame.copy()
    for crop in all_crops:
        cv2.rectangle(annotated, (crop.x1, crop.y1), (crop.x2, crop.y2), (160, 160, 160), 1)
    for crop, label, conf in fired:
        cv2.rectangle(annotated, (crop.x1, crop.y1), (crop.x2, crop.y2), (0, 0, 255), 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(
            annotated,
            text,
            (crop.x1, max(crop.y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAFE SCHOOL AI -- WEAPON zor negatif degerlendirmesi"
    )
    parser.add_argument("--images", required=True, help="Zor negatif goruntu klasoru")
    parser.add_argument("--weapon-weights", required=True, help="Egitilmis weapon modeli (.pt)")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt", help="Poz modeli (.pt)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.05,
        help="Weapon modeli bu esikten dusuk tespitleri uretmez; tarama bunun ustunde yapilir",
    )
    parser.add_argument("--pose-conf", type=float, default=0.4, help="Poz guven esigi")
    parser.add_argument(
        "--crop-size-ratio", type=float, default=0.5, help="El kirpinti boyutu (bbox yuksekligine)"
    )
    parser.add_argument(
        "--keypoint-conf",
        type=float,
        default=0.3,
        help="Bu esigin altindaki bilek keypoint'leri kirpinti uretmez",
    )
    parser.add_argument(
        "--save-annotated",
        default=None,
        help="Verilirse, isaretlenmis goruntuler bu klasore (kategori alt klasorleriyle) yazilir",
    )
    parser.add_argument(
        "--annot-conf",
        type=float,
        default=0.5,
        help="Isaretlemede kirmizi kutu cizilecek minimum guven esigi",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Ayni icerikli (kopyalanmis) goruntuleri de ayri ayri say",
    )
    return parser


def _iter_images(root: Path, dedupe: bool = True) -> list[tuple[Path, str]]:
    """(dosya_yolu, kategori) listesi. Kategori = dogrudan ust klasor adi
    (kok klasorde ise 'root').

    `dedupe=True` (varsayilan): ayni icerikli dosyalar ( or. ayni gorsel birden
    cok kategori klasorune kopyalanmis) yalnizca BIR kez sayilir -- yoksa FP
    orani ve toplam suni sekilde sisirilir."""
    items: list[tuple[Path, str]] = []
    seen_hashes: set[str] = set()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
            continue
        if dedupe:
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
        category = path.parent.name if path.parent != root else "root"
        items.append((path, category))
    return items


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.images)
    if not root.is_dir():
        raise SystemExit(f"Goruntu klasoru bulunamadi: {root}")

    pose = PoseDetector(weights=args.pose_weights, conf=args.pose_conf, device=args.device)
    weapon = YoloWeaponDetector(
        weights=args.weapon_weights, conf=args.min_conf, device=args.device
    )

    images = _iter_images(root, dedupe=not args.no_dedupe)
    if not images:
        raise SystemExit(f"Klasorde goruntu yok: {root}")

    annotated_root = Path(args.save_annotated) if args.save_annotated else None

    results: list[ImageResult] = []
    for path, category in images:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        observations = pose.detect(frame, timestamp=0.0, frame_index=0)
        detections: list[tuple[str, float]] = []
        all_crops: list[HandCrop] = []
        fired: list[tuple[HandCrop, str, float]] = []
        for obs in observations:
            for crop in extract_hand_crops(
                obs, frame, args.crop_size_ratio, args.keypoint_conf
            ):
                all_crops.append(crop)
                for det in weapon.detect(crop.image):
                    detections.append((det.label, det.confidence))
                    if det.confidence >= args.annot_conf:
                        fired.append((crop, det.label, det.confidence))
        results.append(
            ImageResult(
                category=category,
                n_persons=len(observations),
                n_crops=len(all_crops),
                detections=detections,
            )
        )

        # Yalnizca yanlis alarm ureten goruntuleri isaretle (incelenecek olanlar)
        if annotated_root is not None and fired:
            out_dir = annotated_root / category
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / path.name), annotate_frame(frame, fired, all_crops))

    if annotated_root is not None:
        print(f"Isaretlenmis (yanlis alarmli) goruntuler yazildi: {annotated_root}")
    _report(results, root)


def _report(results: list[ImageResult], root: Path) -> None:
    total = len(results)
    total_crops = sum(r.n_crops for r in results)
    no_crop = sum(1 for r in results if r.n_crops == 0)
    categories = sorted({r.category for r in results})

    print("=" * 60)
    print("SAFE SCHOOL AI -- WEAPON zor negatif degerlendirmesi")
    print("=" * 60)
    print(f"Klasor            : {root}")
    print(f"Goruntu           : {total}")
    print(f"El kirpintisi     : {total_crops}")
    print(f"Bilek bulunamayan : {no_crop} goruntu (weapon hic calismaz -> FP uretemez)")
    print(f"Kategoriler       : {', '.join(categories)}")
    print("-" * 60)
    print("Conf-esik taramasi (tum goruntuler negatif -> her tespit yanlis alarm):")
    print(f"{'esik':>6} | {'FP goruntu':>10} | {'FP oran':>8} | {'FP kirpinti':>11} | siniflar")
    print("-" * 60)
    for threshold in _DEFAULT_THRESHOLDS:
        summary = aggregate_at_threshold(results, threshold)
        rate = summary.fp_images / total if total else 0.0
        classes = ", ".join(f"{k}:{v}" for k, v in sorted(summary.per_class.items())) or "-"
        print(
            f"{threshold:>6.2f} | {summary.fp_images:>10} | {rate:>7.1%} | "
            f"{summary.fp_crops:>11} | {classes}"
        )
    print("-" * 60)

    # Operatore giden esik (config varsayilani 0.5) icin kategori kirilimi
    op = aggregate_at_threshold(results, 0.5)
    print("Kategori bazli FP goruntu @conf=0.50:")
    per_cat_total: Counter[str] = Counter(r.category for r in results)
    for category in categories:
        fp = op.per_category_fp_images.get(category, 0)
        n = per_cat_total[category]
        print(f"  {category:<16}: {fp}/{n} ({(fp / n if n else 0):.1%})")
    print("-" * 60)
    print("Not: Bu goruntu-bazli ham FP oranidir. Uretimde alerts/manager.py'nin")
    print("k-of-n zamansal dogrulamasi (ardisik karede tekrar) bu orani daha da dusurur.")
    print("CLAUDE.md 2.1 hedefi: yanlis alarm <= 1/kamera-gun. Esigi, bu set uzerinde")
    print("FP goruntu ~0 olacak sekilde secip detectors.weapon.conf'a yazin.")
    print("=" * 60)


if __name__ == "__main__":
    main()
