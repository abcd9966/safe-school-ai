"""Saglik kontrolu; yetkilendirme gerektirmez."""

from __future__ import annotations

from fastapi import APIRouter

from safeschool.api.schemas import HealthOut

router = APIRouter()


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut()
