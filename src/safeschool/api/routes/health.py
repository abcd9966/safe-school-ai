"""Saglik ve hazirlik kontrolleri.

- `/health`: uygulama ayakta mi (liveness); yetkilendirme gerektirmez.
- `/health/ready`: veritabani erisilebilir mi, kameralar guncel durum
  raporluyor mu, olay yazim hatasi veya iletilmemis bildirim birikti mi
  (readiness). Kisisel veri icermez; yetkilendirme gerektirmez.
- `/runtime`: kamera bazli ayrintili calisma metrikleri (operator yetkisi).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request, Response, status

from safeschool.api.auth import AuthenticatedUser, get_repository, require_operator
from safeschool.api.schemas import HealthOut, ReadinessOut, RuntimeStatusOut
from safeschool.config import StorageConfig
from safeschool.storage.repository import Repository, RuntimeStatus

router = APIRouter()


def _storage_config(request: Request) -> StorageConfig:
    return getattr(request.app.state, "storage_config", None) or StorageConfig()


def _to_out(item: RuntimeStatus, now: float, stale_after_s: float) -> RuntimeStatusOut:
    return RuntimeStatusOut(
        camera_id=item.camera_id,
        pipeline_run_id=item.pipeline_run_id,
        last_frame_at=item.last_frame_at,
        frames_processed=item.frames_processed,
        dropped_frames=item.dropped_frames,
        last_inference_ms=item.last_inference_ms,
        event_queue_depth=item.event_queue_depth,
        event_write_failures=item.event_write_failures,
        last_frame_latency_ms=item.last_frame_latency_ms,
        load_shedding_active=item.load_shedding_active,
        processing_ms=item.processing_ms,
        updated_at=item.updated_at,
        stale=(now - item.updated_at) > stale_after_s,
    )


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut()


@router.get("/health/ready", response_model=ReadinessOut)
def readiness(
    request: Request,
    response: Response,
    repo: Repository = Depends(get_repository),
) -> ReadinessOut:
    storage = _storage_config(request)
    now = time.time()
    try:
        repo.ping()
        statuses = repo.list_runtime_statuses()
        pending_outbox = repo.count_pending_outbox()
    except Exception:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessOut(
            status="unavailable",
            database=False,
            pending_outbox=0,
            reasons=["Veritabanina erisilemiyor"],
            cameras=[],
        )

    cameras = [_to_out(item, now, storage.runtime_stale_after_s) for item in statuses]
    reasons: list[str] = []
    if not cameras:
        reasons.append("Hicbir kamera durum raporlamadi (pipeline calismiyor olabilir)")
    for camera in cameras:
        if camera.stale:
            reasons.append(f"{camera.camera_id}: durum kaydi guncel degil")
        if camera.event_write_failures:
            reasons.append(
                f"{camera.camera_id}: {camera.event_write_failures} olay yazim hatasi"
            )
        if camera.load_shedding_active and not camera.stale:
            reasons.append(
                f"{camera.camera_id}: yuk altinda, seyreklestirilebilir moduller yavaslatildi"
            )
    return ReadinessOut(
        status="degraded" if reasons else "ok",
        database=True,
        pending_outbox=pending_outbox,
        reasons=reasons,
        cameras=cameras,
    )


@router.get("/runtime", response_model=list[RuntimeStatusOut])
def runtime_statuses(
    request: Request,
    user: AuthenticatedUser = Depends(require_operator),
    repo: Repository = Depends(get_repository),
) -> list[RuntimeStatusOut]:
    stale_after_s = _storage_config(request).runtime_stale_after_s
    now = time.time()
    return [_to_out(item, now, stale_after_s) for item in repo.list_runtime_statuses()]
