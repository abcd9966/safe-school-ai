"""Tarayici demosu (site/try/) icin model, ONNX Runtime Web ve ornek videoyu hazirlar.

Bu dosyalar buyuk oldugu icin git'e girmez; bu betik onlari yeniden uretir:
- yolo11n-pose.pt -> site/try/models/yolo11n-pose-320.onnx (Ultralytics ONNX disa aktarimi, 320 px)
- onnxruntime-web (npm, MIT) -> site/try/vendor/ (yalnizca WebAssembly derlemesi)
- data/samples/fall.mp4 (UR Fall fall-01, scripts/fetch_demo_video.py) -> site/try/media/

Internet yalnizca npm paketi icin bu derleme adiminda gerekir; demo sayfasi calisirken
hicbir dis servise baglanmaz ve goruntu tarayicidan cikmaz.

Kullanim: python scripts/build_web_demo.py [--ort-version 1.31.1]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRY = ROOT / "site" / "try"
ORT_FILES = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


def export_model(weights: Path, imgsz: int) -> None:
    from ultralytics import YOLO

    out = TRY / "models" / f"yolo11n-pose-{imgsz}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / weights.name
        shutil.copy2(weights, local)
        exported = YOLO(str(local)).export(
            format="onnx", imgsz=imgsz, opset=17, dynamic=False, device="cpu"
        )
        shutil.copy2(Path(exported), out)
    print(f"model -> {out}")


def fetch_ort(version: str) -> None:
    vendor = TRY / "vendor"
    vendor.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if npm is None:
            raise SystemExit("npm bulunamadi (Node.js gerekli)")
        subprocess.run([npm, "pack", f"onnxruntime-web@{version}", "--silent"], cwd=tmp, check=True)
        tgz = next(Path(tmp).glob("onnxruntime-web-*.tgz"))
        with tarfile.open(tgz) as tar:
            for name in ORT_FILES:
                member = tar.getmember(f"package/dist/{name}")
                src = tar.extractfile(member)
                assert src is not None
                (vendor / name).write_bytes(src.read())
    print(f"onnxruntime-web {version} -> {vendor}")


def copy_sample(sample: Path) -> None:
    if not sample.exists():
        raise SystemExit(f"{sample} yok: once python scripts/fetch_demo_video.py")
    out = TRY / "media" / "urfall-fall01.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(sample), "-an", "-c:v", "libx264",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ],
        check=True,
    )
    print(f"sample -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--ort-version", default="1.31.1")
    parser.add_argument("--sample", type=Path, default=ROOT / "data" / "samples" / "fall.mp4")
    args = parser.parse_args()
    export_model(args.weights, args.imgsz)
    fetch_ort(args.ort_version)
    copy_sample(args.sample)


if __name__ == "__main__":
    main()
