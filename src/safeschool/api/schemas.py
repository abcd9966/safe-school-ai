"""API istek/yanit semalari."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from safeschool.alerts.models import EventStatus


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: str
    role: str
    api_key_rotated_at: float | None = None


class UserCreate(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    role: Literal["operator", "admin"] = "operator"


class UserCreatedOut(UserOut):
    # Anahtar yalnizca bu yanitta bir kez gosterilir; DB'de yalnizca hash'i durur.
    api_key: str


class ApiKeyRotatedOut(BaseModel):
    """Yeni anahtar yalnizca bu yanitta bir kez gosterilir; eskisi aninda gecersizdir."""

    username: str
    api_key: str
    rotated_at: float


class MeOut(BaseModel):
    username: str
    role: str


class AuditEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user: str
    action: str
    timestamp: float
    meta: dict = Field(default_factory=dict)


class ModuleOut(BaseModel):
    """Panelde gosterilen modul durumu (config'ten turetilir)."""

    key: str
    name: str
    group: Literal["davranis", "nesne"]
    state: Literal["on", "partial", "off"]
    state_label: str
    how: str
    measured: str | None = None


class SourceOut(BaseModel):
    id: str
    max_fps: float


class SystemOut(BaseModel):
    """`/system`: panelin ihtiyac duydugu yapilandirma ozeti (kisisel veri yok)."""

    config_loaded: bool
    stream_url: str | None
    sources: list[SourceOut]
    zone_count: int
    confirm_k: int | None
    confirm_n: int | None
    cooldown_s: float | None
    load_shedding_enabled: bool | None
    sheddable: list[str]
    modules: list[ModuleOut]


class HealthOut(BaseModel):
    status: str = "ok"


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_key: str | None = None
    camera_id: str
    event_type: str
    severity: str
    status: str
    score: float
    started_at: float
    last_seen_at: float | None = None
    ended_at: float | None
    created_at: float
    updated_at: float | None = None
    zone_name: str | None
    track_ids: list[int]
    snapshot_path: str | None
    details: dict
    model_version: str | None = None
    config_hash: str | None = None
    zone_version: str | None = None
    pipeline_run_id: str | None = None


class RuntimeStatusOut(BaseModel):
    camera_id: str
    pipeline_run_id: str
    last_frame_at: float | None
    frames_processed: int
    dropped_frames: int
    last_inference_ms: float | None
    event_queue_depth: int
    event_write_failures: int = 0
    last_frame_latency_ms: float | None = None
    # Yuk politikasi: True iken seyreklestirilebilir moduller yavaslatilmis durumda.
    load_shedding_active: bool = False
    processing_ms: float | None = None
    updated_at: float
    # updated_at, storage.runtime_stale_after_s'den eskiyse True.
    stale: bool = False


class ReadinessOut(BaseModel):
    """`/health/ready`: uygulama ayakta mi degil, sistem is gorebilir mi?"""

    status: Literal["ok", "degraded", "unavailable"]
    database: bool
    pending_outbox: int
    reasons: list[str]
    cameras: list[RuntimeStatusOut]


class EventStatusUpdate(BaseModel):
    status: EventStatus
