"""Pipeline'in darbogazlarini bulmak icin cProfile ile profil cikarir.

CLAUDE.md Faz 9: "Profil cikar ve darbogazlari raporla." Ciktiyi
`outputs/profile_report.txt` (ham pstats, cumulative sirali) ve
`outputs/profile_report.md` (kisa ozet + FPS) olarak yazar.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time
from pathlib import Path

from safeschool.config import SourceConfig, load_config
from safeschool.logging_setup import setup_logging
from safeschool.pipeline import Pipeline


def _parse_source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline performans profili cikarir.")
    parser.add_argument(
        "--source", required=True, help="Webcam index, video dosyasi yolu veya rtsp://"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--camera", default=None, help="config'teki hangi kaynak ayari kullanilsin")
    parser.add_argument("--db", default="data/db/profile.db")
    parser.add_argument("--snapshot-dir", default="outputs/profile_snapshots")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--top", type=int, default=20, help="Raporda gosterilecek fonksiyon sayisi")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    config = load_config(args.config)
    if not config.sources:
        raise SystemExit(f"{args.config} icinde hic kaynak tanimli degil")
    base_source = next(
        (s for s in config.sources if s.id == args.camera), config.sources[0]
    )
    source = SourceConfig(
        id=base_source.id, uri=_parse_source(args.source), max_fps=base_source.max_fps
    )

    pipeline = Pipeline.from_config(
        config, source, db_path=args.db, snapshot_dir=args.snapshot_dir
    )

    profiler = cProfile.Profile()
    started_wall = time.monotonic()
    profiler.enable()
    pipeline.run(max_frames=args.max_frames)
    profiler.disable()
    elapsed = time.monotonic() - started_wall

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats_stream = io.StringIO()
    pstats.Stats(profiler, stream=stats_stream).sort_stats("cumulative").print_stats(args.top)
    stats_path = output_dir / "profile_report.txt"
    stats_path.write_text(stats_stream.getvalue(), encoding="utf-8")

    fps = pipeline.frames_processed / elapsed if elapsed > 0 else 0.0
    top_lines = "\n".join(stats_stream.getvalue().splitlines()[: 5 + args.top])

    report_path = output_dir / "profile_report.md"
    report_path.write_text(
        "# SAFE SCHOOL AI - Performans Profili\n\n"
        f"Islenen kare: {pipeline.frames_processed}, gecen sure: {elapsed:.2f} sn, "
        f"ortalama FPS: {fps:.2f}\n\n"
        "> Not: Bu FPS, cProfile'in kendi olcum ek yukuyle calisir; gercek "
        "(profilsiz) FPS daha yuksektir. Gercek FPS icin "
        "`scripts/run_pipeline.py` kullanin.\n\n"
        f"Ham cProfile ciktisi: `{stats_path}`\n\n"
        "## En cok zaman harcanan fonksiyonlar (cumulative)\n\n"
        "```\n" + top_lines + "\n```\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
