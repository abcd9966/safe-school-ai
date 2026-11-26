"""VideoSource'u tek basina calistiran test scripti (Faz 1).

Ileride src/safeschool/pipeline.py tum fazlari (vision, analysis, alerts,
privacy, storage) birbirine baglayacak; bu script su an sadece video okuma
katmanini dogrulamak icin var.
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2

from safeschool.ingest.video_source import VideoSource
from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def _parse_source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAFE SCHOOL AI video kaynagi test scripti")
    parser.add_argument(
        "--source",
        required=True,
        type=_parse_source,
        help="Webcam index, video dosyasi yolu veya rtsp:// URI",
    )
    parser.add_argument("--max-fps", type=float, default=15.0)
    parser.add_argument("--show", action="store_true", help="Ekranda goster")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    source = VideoSource(args.source, max_fps=args.max_fps)
    source.start()

    window_name = "SAFE SCHOOL AI - Faz 1"
    frame_count = 0
    measured_fps = 0.0
    started_at = time.monotonic()

    try:
        while True:
            frame = source.read(timeout=0.3)
            if frame is None:
                if source.ended:
                    logger.info("Video kaynagi sona erdi.")
                    break
                # Canli kaynak (webcam/RTSP) yeniden baglaniyor olabilir;
                # VideoSource bunu kendi icinde yonetir, script beklemeye devam eder.
                continue

            frame_count += 1
            elapsed = time.monotonic() - started_at
            measured_fps = frame_count / elapsed if elapsed > 0 else 0.0

            if args.show:
                display = frame.image.copy()
                cv2.putText(
                    display,
                    f"FPS: {measured_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow(window_name, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif frame_count % 30 == 0:
                logger.info("Kare %d, FPS: %.1f", frame_count, measured_fps)
    except KeyboardInterrupt:
        logger.info("Kullanici tarafindan durduruldu.")
    finally:
        source.stop()
        if args.show:
            cv2.destroyAllWindows()

    logger.info("Toplam %d kare okundu, ortalama FPS: %.1f", frame_count, measured_fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
