"""YOLO model(ler)inin FPS / gecikme / VRAM profillemesi (CLAUDE.md Bolum 9 + 2.1).

Amac: bir modeli (poz, nesne, weapon, smoke_fire) belirli bir cihazda
(ozellikle RTX 3050 gibi tek GPU) olcup su hedefleri dogrulamak:
- Islem hizi >= 10 FPS (dizustu, CLAUDE.md Bolum 9)
- WEAPON icin tespitten uyariya gecikme <= 2 sn (Bolum 2.1)

Gizlilik: profilleme GERCEK goruntu kullanmaz. Varsayilan olarak sentetik
(rastgele) kareler uretir; istenirse --video ile ornek bir dosya verilebilir.
Hicbir kare diske yazilmaz.

Ornek:
    python scripts/profile_fps_vram.py --weights yolo11n-pose.pt --device cuda
    python scripts/profile_fps_vram.py --weights runs/weapon/best.pt \\
        --device cuda --imgsz 640 --iterations 200
"""

from __future__ import annotations

import argparse
import statistics
import time

import cv2
import numpy as np
from ultralytics import YOLO

try:  # torch, VRAM olcumu icin; CPU-only kurulumda da script calisir
    import torch
except ImportError:  # pragma: no cover - ortam bagimli
    torch = None  # type: ignore[assignment]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAFE SCHOOL AI model FPS/VRAM profilleyici")
    parser.add_argument("--weights", required=True, help="YOLO model agirligi (.pt)")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Cikarim cihazi (config.model.device ile ayni anlam)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Cikarim cozunurlugu (kare kenar)")
    parser.add_argument("--conf", type=float, default=0.4, help="Guven esigi")
    parser.add_argument("--iterations", type=int, default=100, help="Olculen kare sayisi")
    parser.add_argument("--warmup", type=int, default=10, help="Olcumden once isinma karesi")
    parser.add_argument(
        "--video",
        default=None,
        help="Istege bagli ornek video; verilmezse sentetik rastgele kare kullanilir",
    )
    return parser


def _make_frame(imgsz: int) -> np.ndarray:
    """Sentetik (rastgele) BGR kare. Gercek goruntu kullanilmaz."""
    return np.random.randint(0, 256, (imgsz, imgsz, 3), dtype=np.uint8)


def _load_frames(video: str | None, imgsz: int, count: int) -> list[np.ndarray]:
    if video is None:
        return [_make_frame(imgsz) for _ in range(count)]

    capture = cv2.VideoCapture(video)
    frames: list[np.ndarray] = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (imgsz, imgsz)))
    capture.release()
    if not frames:
        raise SystemExit(f"Videodan kare okunamadi: {video}")
    # Istenen sayiya ulasmak icin dongusel tekrar
    while len(frames) < count:
        frames.append(frames[len(frames) % len(frames)])
    return frames[:count]


def main() -> None:
    args = build_parser().parse_args()
    device = None if args.device == "auto" else args.device
    use_cuda = torch is not None and torch.cuda.is_available() and args.device != "cpu"

    model = YOLO(args.weights)
    frames = _load_frames(args.video, args.imgsz, args.warmup + args.iterations)

    # Isinma (ilk cikarim cekirdek derleme/transfer maliyetini tasir)
    for i in range(args.warmup):
        model.predict(frames[i], imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)

    resident_mb = 0.0
    if use_cuda:
        torch.cuda.synchronize()
        # Isinma sonrasi yerlesik bellek = model agirliklari + sabit tamponlar.
        # (6 GB kartta es zamanli model planlamasi icin asil onemli olan bu.)
        resident_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    for i in range(args.warmup, args.warmup + args.iterations):
        start = time.perf_counter()
        model.predict(frames[i], imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)
        if use_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    latencies_ms.sort()
    mean_ms = statistics.fmean(latencies_ms)
    p95_ms = latencies_ms[int(len(latencies_ms) * 0.95) - 1]
    fps = 1000.0 / mean_ms if mean_ms > 0 else float("inf")

    print("=" * 52)
    print("SAFE SCHOOL AI -- FPS / Gecikme / VRAM profili")
    print("=" * 52)
    print(f"Agirlik      : {args.weights}")
    print(f"Cihaz        : {args.device}" + (" (GPU bulundu)" if use_cuda else " (CPU)"))
    print(f"Cozunurluk   : {args.imgsz}x{args.imgsz}")
    print(f"Kare sayisi  : {args.iterations} (isinma {args.warmup})")
    print("-" * 52)
    print(f"FPS          : {fps:6.1f}")
    print(f"Gecikme ort. : {mean_ms:6.1f} ms")
    print(f"Gecikme p95  : {p95_ms:6.1f} ms")
    if use_cuda:
        peak_delta_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"Yerlesik VRAM: {resident_mb:6.0f} MB (agirliklar + sabit tamponlar)")
        print(f"Cikarim VRAM : {peak_delta_mb:6.0f} MB (kare basi aktivasyon piki)")
        print(f"Toplam pik   : {resident_mb + peak_delta_mb:6.0f} MB")
    else:
        print("VRAM         : (yok -- CPU)")
    print("-" * 52)
    # CLAUDE.md Bolum 9: >= 10 FPS hedefi
    print(f"Hedef >=10 FPS: {'GECTI' if fps >= 10.0 else 'KALDI'}")
    print("=" * 52)


if __name__ == "__main__":
    main()
