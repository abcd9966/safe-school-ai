"""FastAPI uygulama fabrikasi."""

from __future__ import annotations

import os

from fastapi import FastAPI

from safeschool.api.routes import events as events_routes
from safeschool.api.routes import health as health_routes
from safeschool.api.routes import users as users_routes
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
    app.include_router(users_routes.router)
    return app


def app_factory() -> FastAPI:
    """`uvicorn safeschool.api.main:app_factory --factory` icin sifir
    argumanli fabrika; veritabani yolunu `SAFESCHOOL_DB` ortam
    degiskeninden okur (Docker Compose icin)."""
    return create_app(os.environ.get("SAFESCHOOL_DB", "safeschool.db"))
