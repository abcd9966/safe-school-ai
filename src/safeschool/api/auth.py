"""Basit API anahtari ile yetkilendirme (CLAUDE.md Bolum 4: api/).

Anahtarin kendisi saklanmaz; yalnizca hash'i `users.api_key_hash`
sutununda tutulur ve gelen istegin anahtari hash'lenip karsilastirilir.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from safeschool.storage.repository import Repository

ROLE_OPERATOR = "operator"
ROLE_ADMIN = "admin"
ROLES: tuple[str, ...] = (ROLE_OPERATOR, ROLE_ADMIN)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: str


def get_repository(request: Request) -> Repository:
    return request.app.state.repository


def get_current_user(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    repo: Repository = Depends(get_repository),
) -> AuthenticatedUser:
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="X-API-Key basligi gerekli"
        )

    user = repo.get_user_by_api_key_hash(hash_api_key(x_api_key))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Gecersiz API anahtari"
        )
    return AuthenticatedUser(username=user.username, role=user.role)


def require_role(*allowed_roles: str) -> Callable[..., AuthenticatedUser]:
    """Yalnizca `allowed_roles` icindeki rollere izin veren FastAPI bagimliligi.

    Tanimsiz bir role sahip kullanici (ornek: DB'ye elle yazilmis) hicbir
    endpoint'e erisemez; boylece rol denetimi varsayilan olarak kapalidir.
    """
    unknown = set(allowed_roles) - set(ROLES)
    if unknown:
        raise ValueError(f"Bilinmeyen rol(ler): {sorted(unknown)}")

    def dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bu islem icin yetkiniz yok",
            )
        return user

    return dependency


require_operator = require_role(ROLE_OPERATOR, ROLE_ADMIN)
require_admin = require_role(ROLE_ADMIN)
