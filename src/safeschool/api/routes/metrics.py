"""Yerel `/metrics` (Prometheus metin formati, dis servis yok).

Yalnizca toplu sayilar icerir: kamera calisma metrikleri, tur/durum bazli
olay sayilari, iletilmemis bildirim sayisi ve olay -> pano iletim gecikmesi.
Kisisel veri, goruntu veya track ID icermez. Varsayilan olarak API anahtari
ister (`api.metrics_require_auth`); Prometheus `X-API-Key` veya
`Authorization: Bearer <anahtar>` basligiyla kazir.
"""

from __future__ import annotations

import math
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status

from safeschool.api.auth import get_repository, hash_api_key
from safeschool.config import ApiConfig, StorageConfig
from safeschool.storage.repository import Repository

router = APIRouter()

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
# Iletim gecikmesi ozetinin baktigi pencere.
DELIVERY_WINDOW_S = 3600.0


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(**labels: str) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{key}="{_escape(str(value))}"' for key, value in labels.items())
    return "{" + inner + "}"


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    index = min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[index]


class _Writer:
    def __init__(self) -> None:
        self._lines: list[str] = []
        self._declared: set[str] = set()

    def metric(
        self, name: str, kind: str, help_text: str, value: float | None, **labels: str
    ) -> None:
        if name not in self._declared:
            self._lines.append(f"# HELP {name} {help_text}")
            self._lines.append(f"# TYPE {name} {kind}")
            self._declared.add(name)
        if value is None:
            return
        rendered = "NaN" if isinstance(value, float) and math.isnan(value) else f"{value:g}"
        self._lines.append(f"{name}{_labels(**labels)} {rendered}")

    def render(self) -> str:
        return "\n".join(self._lines) + "\n"


def _authorize(
    request: Request,
    repo: Repository,
    x_api_key: str | None,
    authorization: str | None,
) -> None:
    api_config: ApiConfig = getattr(request.app.state, "api_config", None) or ApiConfig()
    if not api_config.metrics_require_auth:
        return
    key = x_api_key
    if key is None and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key or repo.get_user_by_api_key_hash(hash_api_key(key)) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API anahtari gerekli")


def render_metrics(repo: Repository, storage: StorageConfig, now: float) -> str:
    out = _Writer()
    out.metric("safeschool_up", "gauge", "API ayakta (1).", 1)

    statuses = repo.list_runtime_statuses()
    camera_metrics = (
        ("safeschool_camera_frames_processed_total", "counter",
         "Pipeline'in bu oturumda isledigi kare sayisi.", "frames_processed"),
        ("safeschool_camera_dropped_frames_total", "counter",
         "Tuketici geride kaldigi icin atlanan canli kare sayisi.", "dropped_frames"),
        ("safeschool_camera_inference_ms", "gauge",
         "Son karenin model + analiz suresi (ms).", "last_inference_ms"),
        ("safeschool_camera_processing_ms", "gauge",
         "Ortalama kare isleme suresi (ms, ustel ortalama).", "processing_ms"),
        ("safeschool_camera_frame_latency_ms", "gauge",
         "Kare alimindan islemenin bitisine kadar gecen sure (ms).", "last_frame_latency_ms"),
        ("safeschool_camera_event_queue_depth", "gauge",
         "Diske yazilmayi bekleyen olay sayisi.", "event_queue_depth"),
        ("safeschool_camera_event_write_failures_total", "counter",
         "Basarisiz olay yazimi sayisi.", "event_write_failures"),
    )
    for name, kind, help_text, attr in camera_metrics:
        out.metric(name, kind, help_text, None)
        for item in statuses:
            value = getattr(item, attr)
            if value is not None:
                out.metric(name, kind, help_text, float(value), camera=item.camera_id)
    out.metric("safeschool_camera_load_shedding", "gauge",
               "1: yuk politikasi seyreklestirme uyguluyor.", None)
    out.metric("safeschool_camera_status_age_seconds", "gauge",
               "Kameranin son durum kaydinin yasi (sn).", None)
    out.metric("safeschool_camera_stale", "gauge",
               "1: durum kaydi storage.runtime_stale_after_s'den eski.", None)
    for item in statuses:
        age = max(0.0, now - item.updated_at)
        out.metric("safeschool_camera_load_shedding", "gauge", "",
                   float(item.load_shedding_active), camera=item.camera_id)
        out.metric("safeschool_camera_status_age_seconds", "gauge", "", age,
                   camera=item.camera_id)
        out.metric("safeschool_camera_stale", "gauge", "",
                   float(age > storage.runtime_stale_after_s), camera=item.camera_id)

    out.metric("safeschool_events", "gauge", "Kamera/tur/durum bazli olay sayisi.", None)
    for count in repo.count_events():
        out.metric("safeschool_events", "gauge", "", float(count.count),
                   camera=count.camera_id, type=count.event_type, status=count.status)

    out.metric("safeschool_outbox_pending", "gauge",
               "Henuz hicbir panoya ulasmamis bildirim sayisi.",
               float(repo.count_pending_outbox()))

    latencies = sorted(repo.delivery_latencies(since=now - DELIVERY_WINDOW_S))
    name = "safeschool_alert_delivery_seconds"
    out.metric(name, "summary",
               "Son 1 saatte olayin olusmasindan panoya ulasmasina kadar gecen sure.", None)
    for q in (0.5, 0.95, 1.0):
        out.metric(name, "summary", "", _quantile(latencies, q), quantile=f"{q:g}")
    out._lines.append(f"{name}_sum {sum(latencies):g}")
    out._lines.append(f"{name}_count {len(latencies)}")
    return out.render()


@router.get("/metrics")
def metrics(
    request: Request,
    repo: Repository = Depends(get_repository),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> Response:
    _authorize(request, repo, x_api_key, authorization)
    storage = getattr(request.app.state, "storage_config", None) or StorageConfig()
    return Response(
        content=render_metrics(repo, storage, time.time()),
        media_type=PROMETHEUS_CONTENT_TYPE,
    )
