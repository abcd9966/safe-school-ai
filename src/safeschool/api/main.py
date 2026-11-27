"""FastAPI uygulama fabrikasi."""

from __future__ import annotations

from fastapi import FastAPI

from safeschool.api.routes import events as events_routes
from safeschool.api.routes import health as health_routes
from safeschool.api.routes import ws as ws_routes
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository


def create_app(db_path: str) -> FastAPI:
    app = FastAPI(
        title="SAFE SCHOOL AI API",
        description=(
            "Okul bahcesi icin gizlilik odakli karar destek erken uyari sistemi "
            "-- olay listeleme, detay, durum guncelleme ve canli uyarilar."
        ),
    )
    app.state.repository = Repository(create_session_factory(db_path))

    app.include_router(health_routes.router)
    app.include_router(events_routes.router)
    app.include_router(ws_routes.router)
    return app
