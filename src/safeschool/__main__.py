"""SAFE SCHOOL AI CLI giris noktasi."""

from __future__ import annotations

import argparse
import logging
import sys

from safeschool.config import load_config
from safeschool.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safeschool",
        description=(
            "SAFE SCHOOL AI - okul bahcesi icin gizlilik odakli karar destek "
            "erken uyari sistemi prototipi."
        ),
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Config YAML dosyasi yolu (varsayilan: configs/default.yaml)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Log seviyesi: DEBUG, INFO, WARNING, ERROR (varsayilan: INFO)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(args.log_level)

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        return 1

    logger.info(
        "Config yuklendi: %d kaynak, %d bolge.",
        len(config.sources),
        len(config.zones),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
