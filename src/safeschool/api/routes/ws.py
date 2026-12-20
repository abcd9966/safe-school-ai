"""Yeni olaylari canli yayinlayan WebSocket uc noktasi.

Pipeline (scripts/run_pipeline.py --db) ve API genellikle ayri surecler
oldugundan, canli yayin SQLite'i kisa araliklarla yoklayarak (polling)
yapilir; bu, mesaj kuyrugu gibi ek bir altyapi gerektirmeyen basit ve
yeterli bir prototip cozumudur.

Yetkilendirme: REST ile ayni API anahtari, `X-API-Key` basligi veya
(tarayici WebSocket'leri baslik gonderemedigi icin) `?api_key=` sorgu
parametresiyle verilir. Gecersiz anahtarda baglanti 1008 ile kapatilir.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from safeschool.api.auth import ROLES, hash_api_key
from safeschool.api.schemas import EventOut
from safeschool.storage.repository import Repository

router = APIRouter()

POLL_INTERVAL_S = 1.0


@router.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    repo: Repository = websocket.app.state.repository
    api_key = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
    user = repo.get_user_by_api_key_hash(hash_api_key(api_key)) if api_key else None
    if user is None or user.role not in ROLES:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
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
