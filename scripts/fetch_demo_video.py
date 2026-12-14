"""Demo icin acik veri setinden gercek video indirir (CLAUDE.md Bolum 10).

`data/` git'e girmedigi icin demo videolari repoda tutulmaz; bu script sunum
makinesinde demoyu yeniden uretilebilir kilar. Gercek ogrenci goruntusu
kullanilmaz; kaynaklar acik, lisansli arastirma veri setleridir.

Kaynaklar:
- fall : UR Fall Detection Dataset (Kepski & Kwolek, Rzeszow Univ.), fall-01
  cam0 RGB dizisi -> data/samples/fall.mp4. Kapali alanda, onamli aktor.
  http://fenix.ur.edu.pl/~mkepski/ds/uf.html
- pedestrians : OpenCV ornek yaya videosu (vtest.avi) -> data/samples/
  pedestrians.avi. INTRUSION/CROWD icin birden cok yuruyen kisi.

Ornek:
    python scripts/fetch_demo_video.py --which fall
    python scripts/fetch_demo_video.py --which all
"""

from __future__ import annotations

import argparse
import glob
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import cv2

_SAMPLES_DIR = Path("data/samples")
_LABELS_DIR = Path("data/labels")
_UR_FALL_URL = "http://fenix.ur.edu.pl/~mkepski/ds/data/fall-01-cam0-rgb.zip"
_VTEST_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"

# Demo degerlendirme etiketleri (data/ git'e girmedigi icin burada tutulur).
# fall.mp4: kisi ~7s'de duser (7.0-10.7), kapi onu bolgesinde ~0-5s durur.
_FALL_LABELS = "video,event_type,start_s,end_s\ndata/samples/fall.mp4,FALL,7.0,10.7\n"
_DEMO_LABELS = (
    "video,event_type,start_s,end_s\n"
    "data/samples/fall.mp4,INTRUSION,0.0,5.0\n"
    "data/samples/fall.mp4,FALL,7.0,10.7\n"
)


def _download(url: str, dest: Path) -> None:
    print(f"indiriliyor: {url}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - bilinen, sabit kaynaklar
    print(f"  -> {dest} ({dest.stat().st_size} bayt)")


def fetch_fall(fps: float = 15.0) -> None:
    """UR Fall fall-01 cam0 RGB dizisini indirip data/samples/fall.mp4 yapar."""
    _SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "urfall.zip"
        _download(_UR_FALL_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        pngs = sorted(glob.glob(os.path.join(tmp, "**", "*.png"), recursive=True))
        if not pngs:
            raise SystemExit("UR Fall zip'inde PNG bulunamadi")
        first = cv2.imread(pngs[0])
        height, width = first.shape[:2]
        out = _SAMPLES_DIR / "fall.mp4"
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for png in pngs:
            writer.write(cv2.imread(png))
        writer.release()
        print(f"olusturuldu: {out} ({len(pngs)} kare @ {fps} FPS)")
        _LABELS_DIR.mkdir(parents=True, exist_ok=True)
        (_LABELS_DIR / "fall.csv").write_text(_FALL_LABELS, encoding="utf-8")
        (_LABELS_DIR / "demo.csv").write_text(_DEMO_LABELS, encoding="utf-8")
        print("etiketler yazildi: data/labels/fall.csv, data/labels/demo.csv")


def fetch_pedestrians() -> None:
    """OpenCV vtest.avi -> data/samples/pedestrians.avi (INTRUSION/CROWD)."""
    _SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    _download(_VTEST_URL, _SAMPLES_DIR / "pedestrians.avi")


def main() -> None:
    parser = argparse.ArgumentParser(description="SAFE SCHOOL AI demo videosu indirici")
    parser.add_argument("--which", choices=["fall", "pedestrians", "all"], default="fall")
    args = parser.parse_args()

    if args.which in ("fall", "all"):
        fetch_fall()
    if args.which in ("pedestrians", "all"):
        fetch_pedestrians()


if __name__ == "__main__":
    main()
