"""YOLO-Pose modelini ONNX formatina disa aktarir (Edge AI hazirligi).

CLAUDE.md Faz 9: "ONNX disa aktarma secenegi ekle (Edge AI hazirligi;
TensorRT simdilik yok)." TensorRT donusumu CLAUDE.md Bolum 12.3'te
gelecek is olarak listelenir, bu scriptte yapilmaz.
"""

from __future__ import annotations

import argparse
import logging

from ultralytics import YOLO

from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO-Pose modelini ONNX'e cevirir.")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="FP16 hassasiyetle disa aktar")
    parser.add_argument("--dynamic", action="store_true", help="Dinamik girdi boyutu")
    parser.add_argument("--log-level", default="INFO")
    return parser


def export_to_onnx(weights: str, imgsz: int, half: bool, dynamic: bool) -> str:
    model = YOLO(weights)
    exported_path = model.export(format="onnx", imgsz=imgsz, half=half, dynamic=dynamic)
    return str(exported_path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    exported_path = export_to_onnx(args.weights, args.imgsz, args.half, args.dynamic)
    logger.info("ONNX modeli yazildi: %s", exported_path)
    logger.info("Not: TensorRT donusumu bu fazda yapilmaz (CLAUDE.md Bolum 12.3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
