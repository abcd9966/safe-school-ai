"""FastAPI uygulama fabrikasi."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from safeschool.api.rate_limit import TokenBucketLimiter, rate_limit_middleware
from safeschool.api.routes import events as events_routes
from safeschool.api.routes import health as health_routes
from safeschool.api.routes import metrics as metrics_routes
from safeschool.api.routes import system as system_routes
from safeschool.api.routes import users as users_routes
from safeschool.api.routes import ws as ws_routes
from safeschool.config import ApiConfig, SafeSchoolConfig, StorageConfig, load_config
from safeschool.maintenance import run_maintenance
from safeschool.storage.db import create_session_factory
from safeschool.storage.repository import Repository

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = "configs/default.yaml"
_DEFAULT_OVERRIDES_PATH = "configs/overrides.yaml"
# Operator konsolu: derleme gerektirmeyen statik tek sayfa uygulama.
CONSOLE_DIR = Path(__file__).parent / "console"


async def _maintenance_loop(repository: Repository, config: SafeSchoolConfig) -> None:
    while True:
        try:
            await asyncio.to_thread(run_maintenance, repository, config, time.time())
        except Exception:  # gorev olmemeli; bir sonraki turda tekrar dener
            logger.exception("Bakim gorevi basarisiz")
        await asyncio.sleep(config.maintenance.interval_s)


def create_app(db_path: str, config: SafeSchoolConfig | None = None) -> FastAPI:
    """`config` verilirse uygulama yasam dongusu boyunca periyodik bakim
    gorevi (ZAMAN_ASIMI + saklama temizligi) arka planda calisir."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        task = None
        if config is not None:
            task = asyncio.create_task(_maintenance_loop(app.state.repository, config))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        lifespan=lifespan,
        title="SAFE SCHOOL AI API",
        description=(
            "Okul bahcesi icin gizlilik odakli karar destek erken uyari sistemi "
            "-- olay listeleme, detay, durum guncelleme ve canli uyarilar."
        ),
    )
    storage_config = config.storage if config is not None else StorageConfig()
    api_config = config.api if config is not None else ApiConfig()
    app.state.repository = Repository(create_session_factory(storage_config.db_url or db_path))
    app.state.storage_config = storage_config
    app.state.api_config = api_config
    app.state.config = config
    if api_config.rate_limit_per_minute is not None:
        limiter = TokenBucketLimiter(api_config.rate_limit_per_minute, api_config.rate_limit_burst)
        app.middleware("http")(rate_limit_middleware(limiter))

    app.include_router(health_routes.router)
    app.include_router(metrics_routes.router)
    app.include_router(events_routes.router)
    app.include_router(ws_routes.router)
    app.include_router(users_routes.router)
    app.include_router(system_routes.router)
    if CONSOLE_DIR.is_dir():
        app.mount("/console", StaticFiles(directory=CONSOLE_DIR, html=True), name="console")

        @app.get("/", include_in_schema=False)
        def _root() -> RedirectResponse:
            # Goreli yonlendirme: ters vekil arkasinda (/api/) da dogru calisir.
            return RedirectResponse("console/")

    return app


def app_factory() -> FastAPI:
    """`uvicorn safeschool.api.main:app_factory --factory` icin sifir
    argumanli fabrika; veritabani yolunu `SAFESCHOOL_DB` ortam
    degiskeninden okur (Docker Compose icin). Config `SAFESCHOOL_CONFIG`
    (varsayilan configs/default.yaml) varsa bakim gorevi de etkinlesir."""
    config_path = Path(os.environ.get("SAFESCHOOL_CONFIG", _DEFAULT_CONFIG_PATH))
    overrides_path = os.environ.get("SAFESCHOOL_OVERRIDES", _DEFAULT_OVERRIDES_PATH)
    config = None
    if config_path.exists():
        config = load_config(config_path, overrides_path=overrides_path)
    else:
        logger.warning("Config bulunamadi (%s); arka plan bakim gorevi kapali", config_path)
    return create_app(os.environ.get("SAFESCHOOL_DB", "data/db/safeschool.db"), config=config)
