"""Olay outbox'unu canli yayinlayan WebSocket uc noktasi.

Pipeline (scripts/run_pipeline.py --db) ve API genellikle ayri surecler
oldugundan, olay ve bildirim kaydi pipeline tarafinda ayni DB
transaction'inda yazilir (`event_outbox`). Her baglanti outbox'u kendi
imleciyle okur; bu yuzden ayni anda bagli birden fazla pano ayni mesaji
alir. Bir mesaj en az bir istemciye iletildiginde `published_at` doldurulur.

Imlec:
- `?after=<outbox_id>`: koptuktan sonra kalinan yerden devam (istemci son
  aldigi `outbox_id`'yi saklar).
- Verilmezse henuz hicbir istemciye ulasmamis en eski mesajdan baslanir;
  hic yoksa yalnizca yeni mesajlar gelir. Boylece pano kapaliyken olusan
  bir uyari, ilk baglanan operatore iletilir.

Mesaj bicimi: `EventOut` alanlari + `message_type` (event.created /
event.updated / event.status_changed) + `outbox_id`.

Yetkilendirme: REST ile ayni API anahtari, `X-API-Key` basligi veya
(tarayici WebSocket'leri baslik gonderemedigi icin) `?api_key=` sorgu
parametresiyle verilir. Gecersiz anahtarda baglanti 1008 ile kapatilir.
"""

from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from safeschool.api.auth import ROLES, hash_api_key
from safeschool.api.schemas import EventOut
from safeschool.config import StorageConfig
from safeschool.storage.repository import Repository

router = APIRouter()

_BATCH_SIZE = 100


def _initial_cursor(repo: Repository, after: str | None) -> int:
    if after is not None and after.isdigit():
        return int(after)
    first_pending = repo.first_unpublished_outbox_id()
    if first_pending is not None:
        return first_pending - 1
    return repo.last_outbox_id()


@router.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    repo: Repository = websocket.app.state.repository
    storage: StorageConfig = (
        getattr(websocket.app.state, "storage_config", None) or StorageConfig()
    )
    api_key = websocket.headers.get("x-api-key") or websocket.query_params.get("api_key")
    user = repo.get_user_by_api_key_hash(hash_api_key(api_key)) if api_key else None
    if user is None or user.role not in ROLES:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    cursor = await asyncio.to_thread(
        _initial_cursor, repo, websocket.query_params.get("after")
    )

    try:
        while True:
            messages = await asyncio.to_thread(repo.list_outbox_after, cursor, _BATCH_SIZE)
            for message in messages:
                record = await asyncio.to_thread(repo.get_event, message.event_id)
                if record is not None:
                    payload = EventOut.model_validate(record).model_dump()
                    payload["message_type"] = message.message_type
                    payload["outbox_id"] = message.id
                    await websocket.send_json(payload)
                    await asyncio.to_thread(repo.mark_outbox_published, message.id, time.time())
                cursor = message.id
            if len(messages) < _BATCH_SIZE:
                await asyncio.sleep(storage.outbox_poll_interval_s)
    except WebSocketDisconnect:
        pass
