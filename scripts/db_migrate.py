"""Veritabani gecis araci (Alembic, alembic.ini gerektirmez).

    python scripts/db_migrate.py upgrade  --db data/db/safeschool.db
    python scripts/db_migrate.py current  --db postgresql+psycopg://u:p@db/safeschool
    python scripts/db_migrate.py history
    python scripts/db_migrate.py revision -m "yeni kolon" --autogenerate --db data/db/dev.db

Sistem acilirken (pipeline, API) gecisler zaten otomatik uygulanir; bu arac
durumu gormek ve yeni gecis dosyasi uretmek icindir. `revision --autogenerate`
ORM modelleri (storage/db.py) ile verilen DB'yi karsilastirir.
"""

from __future__ import annotations

import argparse

from alembic import command

from safeschool.storage.db import alembic_config, database_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "action", choices=["upgrade", "downgrade", "current", "history", "revision"]
    )
    parser.add_argument("--db", default="data/db/safeschool.db",
                        help="SQLite dosya yolu veya SQLAlchemy URL")
    parser.add_argument("--target", default=None, help="upgrade/downgrade hedefi")
    parser.add_argument("-m", "--message", default=None)
    parser.add_argument("--autogenerate", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = alembic_config(database_url(args.db))
    if args.action == "upgrade":
        command.upgrade(config, args.target or "head")
    elif args.action == "downgrade":
        if not args.target:
            raise SystemExit("downgrade icin --target gerekli (ornek: 0001_baseline)")
        command.downgrade(config, args.target)
    elif args.action == "current":
        command.current(config, verbose=True)
    elif args.action == "history":
        command.history(config, verbose=True)
    else:
        if not args.message:
            raise SystemExit("revision icin -m/--message gerekli")
        command.revision(config, message=args.message, autogenerate=args.autogenerate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
