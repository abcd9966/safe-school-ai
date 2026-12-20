"""Kullanici yonetimi (yalnizca admin). Her islem audit_log'a yazilir."""

from __future__ import annotations

import secrets
import time

from fastapi import APIRouter, Depends, HTTPException, status

from safeschool.api.auth import AuthenticatedUser, get_repository, hash_api_key, require_admin
from safeschool.api.schemas import UserCreate, UserCreatedOut, UserOut
from safeschool.storage.repository import Repository

router = APIRouter()

_API_KEY_BYTES = 32


@router.get("/users", response_model=list[UserOut])
def list_users(
    user: AuthenticatedUser = Depends(require_admin),
    repo: Repository = Depends(get_repository),
) -> list[UserOut]:
    repo.log_audit(user=user.username, action="kullanici_listelendi", event_id=None,
                   timestamp=time.time())
    return [UserOut.model_validate(record) for record in repo.list_users()]


@router.post("/users", response_model=UserCreatedOut, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreate,
    user: AuthenticatedUser = Depends(require_admin),
    repo: Repository = Depends(get_repository),
) -> UserCreatedOut:
    if repo.get_user_by_username(payload.username) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Kullanici zaten var")

    api_key = secrets.token_urlsafe(_API_KEY_BYTES)
    repo.create_user(payload.username, role=payload.role, api_key_hash=hash_api_key(api_key))
    repo.log_audit(
        user=user.username,
        action="kullanici_olusturuldu",
        event_id=None,
        timestamp=time.time(),
        meta={"username": payload.username, "role": payload.role},
    )
    return UserCreatedOut(username=payload.username, role=payload.role, api_key=api_key)
