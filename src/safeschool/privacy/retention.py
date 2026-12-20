"""Suresi dolan olay goruntulerini (snapshot) diskten silen temizlik gorevi.

CLAUDE.md Bolum 3, madde 4: `retention.days` config'de `null` ise
(varsayilan: kalici saklama) bu gorev hicbir sey silmez. Bir tam sayi
verilmisse, o gunden eski olaylarin snapshot dosyalari silinir; olay
kaydi (meta veri) kalir, yalnizca `snapshot_path` temizlenir.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from safeschool.config import load_config
from safeschool.logging_setup import setup_logging
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository

logger = logging.getLogger(__name__)

_SECONDS_PER_DAY = 86400


def delete_expired_snapshots(
    repository: Repository, retention_days: int | None, now: float
) -> int:
    """Silinen snapshot sayisini dondurur. `retention_days=None` -> no-op (0)."""
    if retention_days is None:
        return 0

    cutoff = now - retention_days * _SECONDS_PER_DAY
    expired = repository.list_events_older_than(cutoff)

    deleted = 0
    for record in expired:
        if record.snapshot_path is None:
            continue
        path = Path(record.snapshot_path)
        if path.exists():
            path.unlink()
        repository.clear_snapshot_path(record.id)
        deleted += 1
    return deleted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Suresi dolan olay goruntulerini temizler (CLI veya zamanlayicidan calistirilir)."
        )
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--db", default="data/db/safeschool.db")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    config = load_config(args.config)
    repository = Repository(create_session_factory(args.db))

    deleted = delete_expired_snapshots(repository, config.retention.days, now=time.time())
    logger.info("%d snapshot silindi.", deleted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
