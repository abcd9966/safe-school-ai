"""Uctan uca isleme hizini (FPS) profilsiz ve kaynak hiz sinirlamasi olmadan olcer.

`profile_pipeline.py` cProfile ek yuku ve ilk karedeki model yukleme/isinma
surelerini de FPS'e katar; `run()` ise kaynagin `max_fps` sinirina takilir. Bu
script kareleri videodan dogrudan okur, ilk `--warmup` kareyi olcume katmaz ve
`Pipeline.process_frame` suresini olcer. Ayrica her modelin kare basina
ortalama suresini ayri ayri raporlar.

Ornek (tum modeller acik):
    python scripts/benchmark_fps.py --source data/samples/fall.mp4 \\
        --weapon-weights runsweapon_crop_full/best.pt \\
        --smoke-fire-weights "results (1)/runs/smoke_fire_m_v2/weights/best.pt"
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from safeschool.config import SourceConfig, load_config
from safeschool.ingest.video_source import Frame
from safeschool.pipeline import Pipeline


def _timed(store: dict[str, list[float]], name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            store[name].append(time.perf_counter() - started)

    return wrapper


def main() -> None:
    ap = argparse.ArgumentParser(description="Uctan uca FPS olcumu (profilsiz)")
    ap.add_argument("--source", required=True, help="Video dosyasi")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--frames", type=int, default=150, help="Olculecek kare sayisi")
    ap.add_argument("--warmup", type=int, default=10, help="Olcume katilmayan ilk kareler")
    ap.add_argument("--weapon-weights", default=None, help="Verilirse silah modulu acilir")
    ap.add_argument("--smoke-fire-weights", default=None, help="Verilirse duman/alev acilir")
    ap.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="config'teki model.device'i ezer",
    )
    args = ap.parse_args()

    config = load_config(args.config)
    source_cfg = config.sources[0]
    detectors = config.detectors
    if args.weapon_weights:
        detectors = detectors.model_copy(
            update={
                "weapon": detectors.weapon.model_copy(
                    update={
                        "model_weights": args.weapon_weights,
                        "enabled_cameras": [source_cfg.id],
                    }
                )
            }
        )
    if args.smoke_fire_weights:
        detectors = detectors.model_copy(
            update={
                "smoke_fire": detectors.smoke_fire.model_copy(
                    update={"model_weights": args.smoke_fire_weights}
                )
            }
        )
    config = config.model_copy(update={"detectors": detectors})
    if args.device:
        config = config.model_copy(
            update={"model": config.model.model_copy(update={"device": args.device})}
        )

    # Windows: SQLite dosyasi acik kalabilir -> temizlik hatasini yut
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pipeline = Pipeline.from_config(
            config,
            SourceConfig(id=source_cfg.id, uri=args.source, max_fps=source_cfg.max_fps),
            db_path=str(Path(tmp) / "bench.db"),
            snapshot_dir=str(Path(tmp) / "snapshots"),
        )

        times: dict[str, list[float]] = defaultdict(list)
        p: Any = pipeline
        p._tracker.track = _timed(times, "poz + takip", p._tracker.track)
        for attr, name in (
            ("_weapon_detector", "silah (el kirpintilari)"),
            ("_vehicle_detector", "arac (COCO)"),
            ("_unattended_detector", "sahipsiz nesne (COCO)"),
            ("_smoke_fire_detector", "duman / alev"),
        ):
            module = getattr(p, attr)
            if module is not None:
                module.evaluate_frame = _timed(times, name, module.evaluate_frame)

        capture = cv2.VideoCapture(args.source)
        images = []
        while len(images) < args.frames + args.warmup:
            ok, image = capture.read()
            if not ok:
                if not images:
                    raise SystemExit(f"Video okunamadi: {args.source}")
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # kisa videoyu basa sar
                continue
            images.append(image)
        capture.release()

        start_ts = time.time()
        total: list[float] = []
        for index, image in enumerate(images):
            frame = Frame(image=image, timestamp=start_ts + index / 15.0, index=index)
            if index == args.warmup:
                times.clear()
            started = time.perf_counter()
            pipeline.process_frame(frame)
            if index >= args.warmup:
                total.append(time.perf_counter() - started)
        pipeline.close()

    mean_s = sum(total) / len(total)
    height, width = images[0].shape[:2]
    print(f"Kaynak: {args.source} ({width}x{height}), cihaz: {config.model.device}, "
          f"olculen kare: {len(total)}")
    print(f"Uctan uca: {mean_s * 1000:.1f} ms/kare = {1.0 / mean_s:.1f} FPS")
    print("Modul bazinda (kare basina ortalama):")
    for name, values in times.items():
        print(f"  {name:<26} {sum(values) / len(total) * 1000:6.1f} ms")


if __name__ == "__main__":
    main()
