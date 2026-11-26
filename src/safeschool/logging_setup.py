"""Loglama kurulumu.

CLAUDE.md Bolum 11: loglarda kisiye ait goruntu veya koordinat dokumu olmaz,
yalnizca olay ozeti yazilir. Bu kisit cagiran koda aittir; burada sadece
ortak format ve seviye ayarlanir.
"""

from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Gecersiz log seviyesi: {level}")

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )
