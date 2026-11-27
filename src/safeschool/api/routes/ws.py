"""Yeni olaylari canli yayinlayan WebSocket uc noktasi.

Pipeline (scripts/run_pipeline.py --db) ve API genellikle ayri surecler
oldugundan, canli yayin SQLite'i kisa araliklarla yoklayarak (polling)
yapilir; bu, mesaj kuyrugu gibi ek bir altyapi gerektirmeyen basit ve
yeterli bir prototip cozumudur.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from safeschool.api.schemas import EventOut
from safeschool.storage.repository import Repository

router = APIRouter()

POLL_INTERVAL_S = 1.0


@router.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    repo: Repository = websocket.app.state.repository
    last_seen_id = 0

    try:
        while True:
            new_records = repo.list_events_with_id_greater_than(last_seen_id)
            for record in new_records:
                await websocket.send_json(EventOut.model_validate(record).model_dump())
                last_seen_id = record.id
            await asyncio.sleep(POLL_INTERVAL_S)
    except WebSocketDisconnect:
        pass
