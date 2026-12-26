"""WEAPON kirpinti-domaini (crop-level) egitim seti madencisi (CLAUDE.md Bolum 2.1).

NEDEN: Uretimdeki weapon cikarimi iki asamalidir -- poz tespiti bilek bulur,
`extract_hand_crops` bilegin cevresinden (kisi bbox yuksekligine gore normalize,
0.5x) kucuk bir KARE kirpinti alir, weapon dedektoru YALNIZCA bu kirpintiya bakar.
Oysa weapon modeli bugune kadar TAM KARE silah fotograflari (katalog) uzerinde
egitildi. Egitim domaini (tam kare) ile cikarim domaini (bilek kirpintisi)
uyusmuyordu; model her el kirpintisinda "elde nesne = silah" onyargisina dusup
zor negatiflerde cok yanlis alarm uretti (held-out val'de arka planin ~%78'i
handgun tahmin edildi).

BU SCRIPT egitim verisini cikarim domenine esitler: pose -> extract_hand_crops
boru hattini ayni parametrelerle gercek goruntuler uzerinde calistirip ciakan
el kirpintilarini kaydeder:
  - Silah etiketi olan kaynaklarda (`--weapon-source`): bir silah GT kutusu
    kirpintiyla yeterince ortusuyorsa POZITIF (kutu kirpinti-yerel koordinata
    remaplanir), aksi halde NEGATIF (bos etiket).
  - Negatif kaynaklarda (`--negative-source`): tum kirpintilar NEGATIF.

Katalog urun fotograflari kendiliginden elenir: kiside yoksa poz bilek bulamaz,
kirpinti uretilmez. Boylece yalnizca gercekten kisi+el iceren, cikarimdakiyle
ayni olcekli kirpintilar egitime girer.

Cikti standart YOLO duzeni: <out>/images/*.jpg + <out>/labels/*.txt (bos = negatif).
Resumable: islenen kaynak goruntuler <out>/_processed.txt'ye yazilir, tekrar
calistirinca atlanir.

Ornek:
    python scripts/mine_hand_crop_dataset.py \\
        --weapon-source data/raw/cctv_guns_yolo \\
        --weapon-source data/raw/weapon_dataset_full_v2:train \\
        --negative-source data/raw/hard_neg_sohas \\
        --negative-source data/hard_negatives \\
        --out data/raw/weapon_handcrops --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import cv2

try:  # `python scripts/...` ile calisirken scripts/ sys.path'tedir; testlerde paket
    from split_handcrop_dataset import video_group_key
except ImportError:  # pragma: no cover
    from scripts.split_handcrop_dataset import video_group_key

from safeschool.vision.hand_crops import HandCrop, extract_hand_crops
from safeschool.vision.pose_detector import PoseDetector

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class GtBox:
    """Tam karedeki normalize ([0,1]) bir silah GT kutusu."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class MineStats:
    images_seen: int = 0
    images_with_crops: int = 0
    crops_positive: int = 0
    crops_negative: int = 0
    boxes_written: int = 0


def parse_source_spec(spec: str) -> tuple[Path, str | None]:
    """`dir` veya `dir:split` cozumler. `split` verilirse images/<split> +
    labels/<split> alt duzeni (full_v2 gibi) kullanilir; yoksa images/ + labels/
    ya da duz goruntu klasoru beklenir."""
    if ":" in spec and not spec[1:3] == ":\\" and spec.rfind(":") > 1:
        # Windows surucu harfini (C:\) split ayracindan ayirt et
        base, _, split = spec.rpartition(":")
        return Path(base), split
    return Path(spec), None


def resolve_image_dir(root: Path, split: str | None) -> Path:
    """Goruntu klasorunu bulur: images/<split>, images/, ya da root'un kendisi."""
    if split:
        cand = root / "images" / split
        if cand.is_dir():
            return cand
    cand = root / "images"
    if cand.is_dir():
        return cand
    return root


def label_path_for(image_path: Path, image_dir: Path, root: Path, split: str | None) -> Path:
    """Bir goruntu icin YOLO etiket (.txt) yolunu turetir. `images`->`labels`
    donusumunu split destekleyecek sekilde yapar."""
    stem = image_path.stem
    if split:
        cand = root / "labels" / split / f"{stem}.txt"
        if cand.parent.is_dir():
            return cand
    cand = root / "labels" / f"{stem}.txt"
    if cand.parent.is_dir():
        return cand
    # Duz klasor: goruntunun yanindaki .txt
    return image_dir / f"{stem}.txt"


def read_gt_boxes(label_file: Path) -> list[GtBox]:
    if not label_file.is_file():
        return []
    boxes: list[GtBox] = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(p) for p in parts[1:5])
        except ValueError:
            continue
        boxes.append(GtBox(cls=cls, cx=cx, cy=cy, w=w, h=h))
    return boxes


def crop_local_label(
    crop: HandCrop, box: GtBox, frame_w: int, frame_h: int, overlap_thresh: float
) -> tuple[int, float, float, float, float] | None:
    """Bir GT kutusunu kirpinti-yerel normalize koordinata cevirir.

    Kutunun kirpintiyla kesisimi, kutu alaninin `overlap_thresh` orani kadarini
    kapliyorsa (yani silahin anlamli bir parcasi kirpintide gorunuyorsa) bir
    (cls, cx, cy, w, h) dondurur; aksi halde None (silah bu kirpintida degil)."""
    # GT kutusu -> tam kare piksel koordinatlari
    gx1 = (box.cx - box.w / 2) * frame_w
    gy1 = (box.cy - box.h / 2) * frame_h
    gx2 = (box.cx + box.w / 2) * frame_w
    gy2 = (box.cy + box.h / 2) * frame_h
    gt_area = max(gx2 - gx1, 0) * max(gy2 - gy1, 0)
    if gt_area <= 0:
        return None

    # Kesisim (kirpinti sinirlari crop.x1..x2 piksel cinsinden)
    ix1 = max(gx1, crop.x1)
    iy1 = max(gy1, crop.y1)
    ix2 = min(gx2, crop.x2)
    iy2 = min(gy2, crop.y2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return None
    if (iw * ih) / gt_area < overlap_thresh:
        return None

    # Kesisim kutusu -> kirpinti-yerel normalize
    cw = crop.x2 - crop.x1
    ch = crop.y2 - crop.y1
    if cw <= 0 or ch <= 0:
        return None
    lcx = ((ix1 + ix2) / 2 - crop.x1) / cw
    lcy = ((iy1 + iy2) / 2 - crop.y1) / ch
    lw = iw / cw
    lh = ih / ch
    return box.cls, lcx, lcy, lw, lh


def _iter_images(image_dir: Path) -> list[Path]:
    return sorted(
        p for p in image_dir.rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file()
    )


def _crop_out_name(image_path: Path, crop: HandCrop, tag: str = "") -> str:
    """Kirpinti icin benzersiz, kaynagi izlenebilir bir dosya adi. `tag`
    (or. `_ds480`) kucultulmus kopyalari ayirir; split ayni gruba koyar."""
    digest = hashlib.md5(
        f"{image_path}|{tag}|{crop.side}|{crop.x1},{crop.y1}".encode()
    ).hexdigest()[:10]
    return f"{image_path.stem}{tag}_{crop.side}_{digest}"


def downscale_to_long_side(frame, long_side: int):  # type: ignore[no-untyped-def]
    """Kareyi uzun kenari `long_side` olacak sekilde kucultur (dusuk
    cozunurluklu CCTV benzetimi). GT kutulari normalize oldugu icin degismez."""
    h, w = frame.shape[:2]
    scale = long_side / max(h, w)
    return cv2.resize(frame, (max(int(w * scale), 1), max(int(h * scale), 1)),
                      interpolation=cv2.INTER_AREA)


def process_source(
    root: Path,
    split: str | None,
    has_weapons: bool,
    pose: PoseDetector,
    args: argparse.Namespace,
    out_images: Path,
    out_labels: Path,
    processed: set[str],
    processed_fp,
    stats: MineStats,
    limit: int | None,
) -> None:
    image_dir = resolve_image_dir(root, split)
    images = _iter_images(image_dir)
    if args.exclude_keys:
        before = len(images)
        images = [p for p in images if video_group_key(p.stem) not in args.exclude_keys]
        print(f"  holdout: {before - len(images)} goruntu atlandi")
    tag = f"{root}" + (f":{split}" if split else "")
    print(f"[{tag}] {len(images)} goruntu ({'silahli' if has_weapons else 'negatif'})")

    done_this = 0
    for image_path in images:
        key = str(image_path)
        if key in processed:
            continue
        if limit is not None and done_this >= limit:
            break
        frame = cv2.imread(str(image_path))
        if frame is None:
            processed_fp.write(key + "\n")
            continue
        tag = ""
        if args.downscale_long_side:
            target = args.rng.choice(args.downscale_long_side)
            if max(frame.shape[:2]) <= target * 1.25:
                processed_fp.write(key + "\n")
                continue  # zaten kucuk: kucuk-kopya domenine katkisi yok
            frame = downscale_to_long_side(frame, target)
            tag = f"_ds{target}"
        fh, fw = frame.shape[:2]
        stats.images_seen += 1
        done_this += 1

        gt_boxes: list[GtBox] = []
        if has_weapons:
            gt_boxes = read_gt_boxes(
                label_path_for(image_path, image_dir, root, split)
            )

        observations = pose.detect(frame, timestamp=0.0, frame_index=0)
        wrote_any = False
        for obs in observations:
            for crop in extract_hand_crops(
                obs, frame, args.crop_size_ratio, args.keypoint_conf
            ):
                if crop.image.size == 0:
                    continue
                labels: list[tuple[int, float, float, float, float]] = []
                for box in gt_boxes:
                    mapped = crop_local_label(crop, box, fw, fh, args.overlap_thresh)
                    if mapped is not None:
                        labels.append(mapped)

                name = _crop_out_name(image_path, crop, tag)
                img_out = out_images / f"{name}.jpg"
                lbl_out = out_labels / f"{name}.txt"
                cv2.imwrite(str(img_out), crop.image)
                if labels:
                    lbl_out.write_text(
                        "\n".join(
                            f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                            for c, cx, cy, w, h in labels
                        )
                        + "\n"
                    )
                    stats.crops_positive += 1
                    stats.boxes_written += len(labels)
                else:
                    lbl_out.write_text("")  # bos = negatif
                    stats.crops_negative += 1
                wrote_any = True

        if wrote_any:
            stats.images_with_crops += 1
        processed_fp.write(key + "\n")
        processed_fp.flush()

        if stats.images_seen % 500 == 0:
            print(
                f"  ... {stats.images_seen} goruntu | "
                f"poz {stats.crops_positive} / neg {stats.crops_negative} kirpinti"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAFE SCHOOL AI -- WEAPON kirpinti-domaini egitim seti madencisi"
    )
    parser.add_argument(
        "--weapon-source",
        action="append",
        default=[],
        help="Silah etiketli kaynak (dir veya dir:split). Birden cok verilebilir.",
    )
    parser.add_argument(
        "--negative-source",
        action="append",
        default=[],
        help="Silahsiz (negatif) kaynak. Tum kirpintilar negatif. Birden cok.",
    )
    parser.add_argument("--out", required=True, help="Cikti kok klasoru")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--pose-conf", type=float, default=0.4)
    parser.add_argument(
        "--crop-size-ratio", type=float, default=0.5, help="Eval ile BIREBIR ayni olmali"
    )
    parser.add_argument("--keypoint-conf", type=float, default=0.3)
    parser.add_argument(
        "--overlap-thresh",
        type=float,
        default=0.3,
        help="GT silah kutusunun bu kadar orani kirpintida ise kirpinti pozitif sayilir",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Her kaynaktan en fazla N goruntu isle (deneme/kalibrasyon icin)",
    )
    parser.add_argument(
        "--downscale-long-side",
        type=int,
        action="append",
        default=[],
        help="Her goruntuyu bu uzun kenar degerlerinden rastgele birine kucultup madencilik "
        "yap (dusuk cozunurluklu CCTV kopyasi). Birden cok verilebilir.",
    )
    parser.add_argument(
        "--exclude-groups",
        default=None,
        help="Bu dosyadaki video grup anahtarlarini atla (olay testi holdout'u)",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.rng = random.Random(args.seed)
    args.exclude_keys = set()
    if args.exclude_groups:
        args.exclude_keys = {
            ln.strip() for ln in Path(args.exclude_groups).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        }
    out = Path(args.out)
    out_images = out / "images"
    out_labels = out / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    processed_file = out / "_processed.txt"
    processed: set[str] = set()
    if processed_file.is_file():
        processed = set(processed_file.read_text().splitlines())
        print(f"Resume: {len(processed)} goruntu zaten islenmis, atlanacak.")

    pose = PoseDetector(weights=args.pose_weights, conf=args.pose_conf, device=args.device)
    stats = MineStats()

    with processed_file.open("a", encoding="utf-8") as processed_fp:
        for spec in args.weapon_source:
            root, split = parse_source_spec(spec)
            process_source(
                root, split, True, pose, args, out_images, out_labels,
                processed, processed_fp, stats, args.limit,
            )
        for spec in args.negative_source:
            root, split = parse_source_spec(spec)
            process_source(
                root, split, False, pose, args, out_images, out_labels,
                processed, processed_fp, stats, args.limit,
            )

    print("=" * 60)
    print("Kirpinti madencisi tamamlandi")
    print("=" * 60)
    print(f"Goruntu islenen        : {stats.images_seen}")
    print(f"Kirpinti ureten goruntu: {stats.images_with_crops}")
    print(f"POZITIF kirpinti        : {stats.crops_positive} ({stats.boxes_written} kutu)")
    print(f"NEGATIF kirpinti        : {stats.crops_negative}")
    total = stats.crops_positive + stats.crops_negative
    if total:
        print(f"Negatif orani           : {stats.crops_negative / total:.1%}")
    print(f"Cikti                   : {out}")


if __name__ == "__main__":
    main()
