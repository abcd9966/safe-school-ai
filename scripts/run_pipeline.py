"""Video kaynagini okuyup, istege bagli olarak poz tespiti + takip calistiran
test scripti (Faz 1-2).

Ileride src/safeschool/pipeline.py tum fazlari (analysis, alerts, privacy,
storage) birbirine baglayacak; bu script su an ingest ve vision katmanlarini
tek basina dogrulamak icin var.
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np

from safeschool.ingest.video_source import VideoSource
from safeschool.logging_setup import setup_logging
from safeschool.vision.pose_detector import SKELETON_EDGES, PersonObservation
from safeschool.vision.tracker import PoseTracker

logger = logging.getLogger(__name__)

_KEYPOINT_CONF_THRESHOLD = 0.3


def _parse_source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAFE SCHOOL AI video + poz/takip test scripti")
    parser.add_argument(
        "--source",
        required=True,
        type=_parse_source,
        help="Webcam index, video dosyasi yolu veya rtsp:// URI",
    )
    parser.add_argument("--max-fps", type=float, default=15.0)
    parser.add_argument("--show", action="store_true", help="Ekranda goster")
    parser.add_argument(
        "--no-pose", action="store_true", help="Poz tespiti/takibi calistirma, sadece video oku"
    )
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--log-level", default="INFO")
    return parser


def _draw_overlay(
    image: np.ndarray, observations: list[PersonObservation], fps: float
) -> np.ndarray:
    for obs in observations:
        x1, y1, x2, y2 = (int(v) for v in (obs.bbox.x1, obs.bbox.y1, obs.bbox.x2, obs.bbox.y2))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {obs.track_id}" if obs.track_id is not None else "ID ?"
        cv2.putText(
            image, label, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

        points = obs.keypoints
        for i, j in SKELETON_EDGES:
            if points[i].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            if points[j].confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            p1 = (int(points[i].x), int(points[i].y))
            p2 = (int(points[j].x), int(points[j].y))
            cv2.line(image, p1, p2, (255, 128, 0), 2)
        for kp in points:
            if kp.confidence < _KEYPOINT_CONF_THRESHOLD:
                continue
            cv2.circle(image, (int(kp.x), int(kp.y)), 3, (0, 0, 255), -1)

    cv2.putText(image, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return image


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    source = VideoSource(args.source, max_fps=args.max_fps)
    source.start()

    tracker: PoseTracker | None = None
    if not args.no_pose:
        tracker = PoseTracker(weights=args.pose_weights, conf=args.conf, device=args.device)

    window_name = "SAFE SCHOOL AI - Faz 1-2"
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

            observations: list[PersonObservation] = []
            if tracker is not None:
                observations = tracker.track(frame.image, frame.timestamp, frame.index)

            if args.show:
                display = _draw_overlay(frame.image.copy(), observations, measured_fps)
                cv2.imshow(window_name, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif frame_count % 30 == 0:
                logger.info(
                    "Kare %d, FPS: %.1f, kisi: %d", frame_count, measured_fps, len(observations)
                )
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
