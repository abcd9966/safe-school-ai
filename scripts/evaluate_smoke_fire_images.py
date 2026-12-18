"""SMOKE_FIRE goruntu (alarm) duzeyinde degerlendirme ve conf-esik taramasi.

Egitimdeki P/R/mAP kutu duzeyindedir: dumanin siniri belirsiz oldugu icin kutu
eslesmesi alarm sisteminin basarisini oldugundan dusuk gosterir. Alarm icin
asil soru "bu karede duman/alev var mi?" sorusudur. Bu script her goruntu icin
modelin en yuksek guvenini alir ve esik taramasi yapar:
  - POZITIF goruntu (etiket dosyasi bos degil): alarm recall'u
  - NEGATIF goruntu (bos etiket, ornegin FASDD `neitherFireNorSmoke`):
    yanlis alarm orani
Ayrica alev ve duman icin sinif bazinda recall verir.

Egitimde/model seciminde kullanilmamis bir liste verin (ornegin Kaggle
zip'indeki `images/test` adlari).

Ornek:
    python scripts/evaluate_smoke_fire_images.py \\
        --images data/raw/smoke_fire_datasets/fasdd_cv/images \\
        --labels data/raw/smoke_fire_datasets/fasdd_cv/labels \\
        --list fasdd_test_names.txt \\
        --weights "results (1)/runs/smoke_fire_m_v2/weights/best.pt" --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

_THRESHOLDS = (0.25, 0.3, 0.4, 0.5, 0.6, 0.7)


def _label_classes(label_path: Path) -> set[int]:
    if not label_path.is_file():
        return set()
    classes: set[int] = set()
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if parts:
            classes.add(int(float(parts[0])))
    return classes


def main() -> None:
    ap = argparse.ArgumentParser(description="SMOKE_FIRE goruntu duzeyi degerlendirme")
    ap.add_argument("--images", required=True, help="Goruntu klasoru")
    ap.add_argument("--labels", required=True, help="YOLO etiket klasoru")
    ap.add_argument("--list", required=True, help="Degerlendirilecek goruntu adlari (satir basi)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default=None, help="cuda | cpu (bos = otomatik)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(_THRESHOLDS))
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = {int(k): v for k, v in model.names.items()}
    smoke_id = next(k for k, v in names.items() if v == "smoke")
    fire_id = next(k for k, v in names.items() if v == "fire")

    images_dir, labels_dir = Path(args.images), Path(args.labels)
    image_names = [n.strip() for n in Path(args.list).read_text().splitlines() if n.strip()]

    # (gercek siniflar, {sinif: en yuksek guven})
    records: list[tuple[set[int], dict[int, float]]] = []
    for index, name in enumerate(image_names):
        image = cv2.imread(str(images_dir / name))
        if image is None:
            continue
        result = model.predict(
            image, conf=args.min_conf, imgsz=args.imgsz, device=args.device, verbose=False
        )[0]
        best: dict[int, float] = {}
        if result.boxes is not None:
            pairs = zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=True)
            for cls, conf in pairs:
                best[int(cls)] = max(best.get(int(cls), 0.0), float(conf))
        records.append((_label_classes(labels_dir / f"{Path(name).stem}.txt"), best))
        if (index + 1) % 2000 == 0:
            print(f"  {index + 1}/{len(image_names)}")

    positives = [r for r in records if r[0]]
    negatives = [r for r in records if not r[0]]
    with_fire = [r for r in records if fire_id in r[0]]
    with_smoke = [r for r in records if smoke_id in r[0]]
    print(
        f"Goruntu: {len(records)} | pozitif {len(positives)} (alev {len(with_fire)}, "
        f"duman {len(with_smoke)}) | negatif {len(negatives)}"
    )

    def rate(rows: list[tuple[set[int], dict[int, float]]], t: float, cls: int | None) -> float:
        if not rows:
            return 0.0
        if cls is None:
            hits = sum(1 for _, best in rows if best and max(best.values()) >= t)
        else:
            hits = sum(1 for _, best in rows if best.get(cls, 0.0) >= t)
        return hits / len(rows)

    print("=" * 74)
    print(f"{'esik':>5} | {'alarm recall':>12} | {'yanlis alarm':>12} | "
          f"{'alev recall':>11} | {'duman recall':>12}")
    print("-" * 74)
    for t in sorted(args.thresholds):
        print(
            f"{t:>5.2f} | {rate(positives, t, None):>11.1%} | {rate(negatives, t, None):>11.1%} | "
            f"{rate(with_fire, t, fire_id):>10.1%} | {rate(with_smoke, t, smoke_id):>11.1%}"
        )
    print("=" * 74)
    print("Not: goruntu duzeyi tek kare olcumudur; sahada alarm, ayni olayin art arda")
    print("birkac karede tekrar etmesini (k-of-n) bekler.")


if __name__ == "__main__":
    main()
