"""Olay listeleme/detay/durum guncelleme/snapshot uc noktalari.

CLAUDE.md Bolum 3, madde 5: olay goruntuleme, durum degistirme ve disa
aktarma islemleri `audit_log`'a yazilir (kim, ne zaman, ne yapti).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from safeschool.alerts.manager import is_valid_transition
from safeschool.alerts.models import EventStatus
from safeschool.api.auth import AuthenticatedUser, get_current_user, get_repository
from safeschool.api.schemas import EventOut, EventStatusUpdate
from safeschool.storage.repository import Repository

router = APIRouter()


@router.get("/events", response_model=list[EventOut])
def list_events(
    event_type: str | None = None,
    severity: str | None = None,
    status: str | None = None,
    camera_id: str | None = None,
    since: float | None = None,
    until: float | None = None,
    user: AuthenticatedUser = Depends(get_current_user),
    repo: Repository = Depends(get_repository),
) -> list[EventOut]:
    records = repo.list_events(
        event_type=event_type,
        severity=severity,
        status=status,
        camera_id=camera_id,
        created_after=since,
        created_before=until,
    )
    return [EventOut.model_validate(record) for record in records]


@router.get("/events/{event_id}", response_model=EventOut)
def get_event(
    event_id: int,
    user: AuthenticatedUser = Depends(get_current_user),
    repo: Repository = Depends(get_repository),
) -> EventOut:
    record = repo.get_event(event_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Olay bulunamadi")

    repo.log_audit(
        user=user.username, action="goruntuleme", event_id=event_id, timestamp=time.time()
    )
    return EventOut.model_validate(record)


@router.patch("/events/{event_id}/status", response_model=EventOut)
def update_event_status(
    event_id: int,
    payload: EventStatusUpdate,
    user: AuthenticatedUser = Depends(get_current_user),
    repo: Repository = Depends(get_repository),
) -> EventOut:
    record = repo.get_event(event_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Olay bulunamadi")

    current_status = EventStatus(record.status)
    if not is_valid_transition(current_status, payload.status):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Gecersiz durum gecisi: {current_status.value} -> {payload.status.value}",
        )

    repo.update_event_status(event_id, payload.status.value)
    repo.log_audit(
        user=user.username,
        action=f"durum_degisti:{payload.status.value}",
        event_id=event_id,
        timestamp=time.time(),
    )

    updated = repo.get_event(event_id)
    assert updated is not None
    return EventOut.model_validate(updated)


@router.get("/events/{event_id}/snapshot")
def get_snapshot(
    event_id: int,
    user: AuthenticatedUser = Depends(get_current_user),
    repo: Repository = Depends(get_repository),
) -> FileResponse:
    record = repo.get_event(event_id)
    if record is None or record.snapshot_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Goruntu bulunamadi")

    repo.log_audit(
        user=user.username,
        action="goruntu_disa_aktarma",
        event_id=event_id,
        timestamp=time.time(),
    )
    return FileResponse(record.snapshot_path)
