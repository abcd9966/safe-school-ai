"""Panel/API icin bir kullanici ve API anahtari olusturur.

Anahtarin kendisi saklanmaz, yalnizca hash'i (`users.api_key_hash`) yazilir.

Ornek:
    python scripts/create_user.py --db data/db/events.db --username operator1 \\
        --api-key gizli-anahtar
"""

from __future__ import annotations

import argparse

from safeschool.api.auth import hash_api_key
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Panel/API kullanicisi olusturur")
    ap.add_argument("--db", required=True, help="Sistemin kullandigi SQLite dosyasi")
    ap.add_argument("--username", required=True)
    ap.add_argument("--api-key", required=True, help="Panelde girilecek anahtar")
    ap.add_argument("--role", default="operator", choices=["operator", "admin"])
    args = ap.parse_args(argv)

    repo = Repository(create_session_factory(args.db))
    key_hash = hash_api_key(args.api_key)
    if repo.get_user_by_api_key_hash(key_hash) is not None:
        print("Bu anahtarla bir kullanici zaten var; panelde dogrudan kullanabilirsiniz.")
        return 0
    repo.create_user(args.username, role=args.role, api_key_hash=key_hash)
    print(f"Kullanici olusturuldu: {args.username} ({args.role}) -> {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
