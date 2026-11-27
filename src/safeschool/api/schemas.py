"""API istek/yanit semalari."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from safeschool.alerts.models import EventStatus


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
