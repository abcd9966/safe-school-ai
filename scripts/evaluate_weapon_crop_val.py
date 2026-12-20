"""WEAPON kirpinti-domaini HELD-OUT degerlendirmesi (gate sinyali).

`weapon_handcrops/val.txt` uzerinde (egitimde GORULMEYEN kirpintilar) dogrudan
weapon modelini calistirir ve conf-esik taramasi yapar:
  - NEGATIF kirpintilarda (bos etiket) yanlis pozitif orani = modelin 'elde
    nesne=silah' halusinasyonu. Eski tam-kare modelde held-out arka planin
    ~%78'i handgun tahmin ediliyordu; bu metrigin dustugunu gormek istiyoruz.
  - POZITIF kirpintilarda (silah kutusu var) recall = silahi hala yakaliyor mu.

Boylece 'recall>=85% ∧ dusuk FP'yi birlikte saglayan ortak esik var mi' sorusu
SIZINTISIZ veriyle yanitlanir (gate scripti schoolyard imgleri uzerinde calisir
ama onlarin kirpintilari egitime katildi -> kontamine; bu script temiz olani).

Ornek:
    python scripts/evaluate_weapon_crop_val.py \\
        --val data/raw/weapon_handcrops/val.txt \\
        --weapon-weights runs/detect/runsweapon_crop/weapon_m_crop_test/weights/best.pt \\
        --device cuda --sample 0
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2

from safeschool.vision.weapon_detector import YoloWeaponDetector

_THRESHOLDS = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8)
_NAMES = {0: "handgun", 1: "long_gun", 2: "knife"}


def label_for(image_path: Path) -> Path:
    # .../images/name.jpg -> .../labels/name.txt
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def is_positive(image_path: Path) -> bool:
    lf = label_for(image_path)
    return lf.is_file() and bool(lf.read_text().strip())


def main() -> None:
    ap = argparse.ArgumentParser(description="WEAPON held-out kirpinti degerlendirmesi")
    ap.add_argument("--val", required=True, help="val.txt (mutlak goruntu yollari)")
    ap.add_argument("--weapon-weights", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Her sinif (poz/neg) icin en fazla N kirpinti (0 = hepsi). Hizli sinyal icin.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(_THRESHOLDS),
        help="Taranacak conf esikleri.",
    )
    args = ap.parse_args()

    paths = [Path(line) for line in Path(args.val).read_text().splitlines() if line.strip()]
    pos = [p for p in paths if is_positive(p)]
    neg = [p for p in paths if not is_positive(p)]
    if args.sample > 0:
        rng = random.Random(args.seed)
        rng.shuffle(pos)
        rng.shuffle(neg)
        pos = pos[: args.sample]
        neg = neg[: args.sample]
    print(f"POZITIF kirpinti: {len(pos)} | NEGATIF kirpinti: {len(neg)}")

    weapon = YoloWeaponDetector(weights=args.weapon_weights, conf=args.min_conf, device=args.device)

    # Her kirpinti icin en yuksek guven tespitini sakla
    neg_maxconf: list[float] = []
    neg_hallucination_class: list[Counter] = []  # esik ustu hangi sinif
    pos_maxconf: list[float] = []

    for p in neg:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        dets = weapon.detect(frame)
        neg_maxconf.append(max((d.confidence for d in dets), default=0.0))
        c: Counter = Counter()
        for d in dets:
            c[d.label] = max(c[d.label], d.confidence)
        neg_hallucination_class.append(c)

    for p in pos:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        dets = weapon.detect(frame)
        pos_maxconf.append(max((d.confidence for d in dets), default=0.0))

    print("=" * 66)
    print("HELD-OUT kirpinti gate sinyali (egitimde gorulmeyen val kirpintilari)")
    print("=" * 66)
    print(f"{'esik':>6} | {'NEG FP orani':>12} | {'POZ recall':>10} | fark(recall-FP)")
    print("-" * 66)
    best = None
    for t in sorted(args.thresholds):
        fp = sum(1 for m in neg_maxconf if m >= t) / len(neg_maxconf) if neg_maxconf else 0.0
        rec = sum(1 for m in pos_maxconf if m >= t) / len(pos_maxconf) if pos_maxconf else 0.0
        gap = rec - fp
        flag = ""
        if rec >= 0.85 and fp <= 0.05:
            flag = "  <-- HEDEF (recall>=85% & FP<=5%)"
        print(f"{t:>6.2f} | {fp:>11.1%} | {rec:>9.1%} | {gap:>+.3f}{flag}")
        if best is None or gap > best[1]:
            best = (t, gap, fp, rec)
    print("-" * 66)
    if best:
        print(f"En iyi ayrim esigi: {best[0]:.2f} (recall {best[3]:.1%}, FP {best[2]:.1%})")
    # Negatif halusinasyonun sinif kirilimi @0.50
    hall = Counter()
    for c in neg_hallucination_class:
        for lbl, conf in c.items():
            if conf >= 0.5:
                hall[lbl] += 1
    if hall:
        print("Neg halusinasyon @0.50 sinif kirilimi:",
              ", ".join(f"{k}:{v}" for k, v in hall.most_common()))
    print("=" * 66)


if __name__ == "__main__":
    main()
