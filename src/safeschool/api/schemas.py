"""API istek/yanit semalari."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from safeschool.alerts.models import EventStatus


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: str
    role: str


class UserCreate(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    role: Literal["operator", "admin"] = "operator"


class UserCreatedOut(UserOut):
    # Anahtar yalnizca bu yanitta bir kez gosterilir; DB'de yalnizca hash'i durur.
    api_key: str


class HealthOut(BaseModel):
    status: str = "ok"


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: str
    event_type: str
    severity: str
    status: str
    score: float
    started_at: float
    ended_at: float | None
    created_at: float
    zone_name: str | None
    track_ids: list[int]
    snapshot_path: str | None
    details: dict


class EventStatusUpdate(BaseModel):
    status: EventStatus
