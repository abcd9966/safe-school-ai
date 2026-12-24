"""events/audit_log/users icin repository katmani.

CLAUDE.md Bolum 4: "Repository katmani disindaki kod dogrudan SQL yazmaz."
Bu dosyanin disinda hicbir modul SQLAlchemy sorgusu calistirmamalidir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session, sessionmaker

from safeschool.alerts.models import Event, EventStatus
from safeschool.storage.db import (
    AuditLogRecord,
    EventRecord,
    OutboxRecord,
    RuntimeStatusRecord,
    UserRecord,
)

# Outbox mesaj turleri (WebSocket istemcilerine `message_type` olarak gider).
MSG_EVENT_CREATED = "event.created"
MSG_EVENT_UPDATED = "event.updated"
MSG_EVENT_STATUS_CHANGED = "event.status_changed"


@dataclass(frozen=True)
class OutboxMessage:
    id: int
    event_id: int
    message_type: str


@dataclass(frozen=True)
class EventProvenance:
    """Bir olayi ureten calisma ortami: hangi model, hangi config, hangi
    bolge tanimi ve hangi pipeline oturumu. Degerlendirme ve hata analizinde
    "bu alarm hangi ayarlarla uretildi?" sorusunu cevaplar."""

    model_version: str | None = None
    config_hash: str | None = None
    zone_version: str | None = None
    pipeline_run_id: str | None = None


@dataclass(frozen=True)
class RuntimeStatus:
    camera_id: str
    pipeline_run_id: str
    last_frame_at: float | None
    frames_processed: int
    dropped_frames: int
    last_inference_ms: float | None
    event_queue_depth: int
    updated_at: float
    event_write_failures: int = 0
    last_frame_latency_ms: float | None = None
    load_shedding_active: bool = False
    processing_ms: float | None = None


@dataclass(frozen=True)
class EventCount:
    camera_id: str
    event_type: str
    status: str
    count: int


class Repository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_event(
        self,
        event: Event,
        snapshot_path: str | None,
        created_at: float,
        provenance: EventProvenance | None = None,
    ) -> int:
        origin = provenance or EventProvenance()
        with self._session_factory() as session:
            record = EventRecord(
                event_key=event.event_key,
                camera_id=event.camera_id,
                event_type=event.event_type.value,
                severity=event.severity.value,
                status=event.status.value,
                score=event.score,
                started_at=event.started_at,
                last_seen_at=event.last_seen_at,
                ended_at=event.ended_at,
                created_at=created_at,
                updated_at=created_at,
                zone_name=event.zone_name,
                track_ids=list(event.track_ids),
                snapshot_path=snapshot_path,
                details=dict(event.details),
                model_version=origin.model_version,
                config_hash=origin.config_hash,
                zone_version=origin.zone_version,
                pipeline_run_id=origin.pipeline_run_id,
            )
            session.add(record)
            session.flush()
            # Olay ve bildirim kaydi ayni transaction'da: "DB'ye yazildi ama
            # bildirim kaydi yok" durumu olusamaz.
            session.add(
                OutboxRecord(
                    event_id=record.id, message_type=MSG_EVENT_CREATED, created_at=created_at
                )
            )
            session.commit()
            session.refresh(record)
            return record.id

    def update_event_status(
        self, event_id: int, status: str, updated_at: float | None = None
    ) -> None:
        timestamp = time.time() if updated_at is None else updated_at
        with self._session_factory() as session:
            record = session.get(EventRecord, event_id)
            if record is None:
                raise ValueError(f"Olay bulunamadi: {event_id}")
            record.status = status
            record.updated_at = timestamp
            session.add(
                OutboxRecord(
                    event_id=event_id,
                    message_type=MSG_EVENT_STATUS_CHANGED,
                    created_at=timestamp,
                )
            )
            session.commit()

    def update_event_from_domain(self, event: Event, updated_at: float) -> bool:
        """Pipeline'daki mutable olay durumunu kalici kayda yansitir.

        Operatorun API uzerinden degistirdigi `status` burada bilerek
        ezilmez; pipeline yalnizca tespit zamanini/skorunu/detayini gunceller.
        Yalnizca operator icin anlamli degisiklikler (onem artisi, olayin
        bitmesi) outbox'a yazilir; periyodik checkpoint'ler panoyu bogmaz.
        """
        with self._session_factory() as session:
            record = (
                session.query(EventRecord)
                .filter(EventRecord.event_key == event.event_key)
                .first()
            )
            if record is None:
                return False
            notify = record.severity != event.severity.value or (
                record.ended_at is None and event.ended_at is not None
            )
            record.severity = event.severity.value
            record.score = event.score
            record.last_seen_at = event.last_seen_at
            record.ended_at = event.ended_at
            record.details = dict(event.details)
            record.updated_at = updated_at
            if notify:
                session.add(
                    OutboxRecord(
                        event_id=record.id,
                        message_type=MSG_EVENT_UPDATED,
                        created_at=updated_at,
                    )
                )
            session.commit()
            return True

    def ping(self) -> None:
        """Veritabani baglantisini dogrular; erisilemezse istisna firlatir."""
        with self._session_factory() as session:
            session.execute(text("SELECT 1"))

    def get_event(self, event_id: int) -> EventRecord | None:
        with self._session_factory() as session:
            return session.get(EventRecord, event_id)

    def list_events(
        self,
        event_type: str | None = None,
        severity: str | None = None,
        status: str | None = None,
        camera_id: str | None = None,
        created_after: float | None = None,
        created_before: float | None = None,
    ) -> list[EventRecord]:
        with self._session_factory() as session:
            query = session.query(EventRecord)
            if event_type is not None:
                query = query.filter(EventRecord.event_type == event_type)
            if severity is not None:
                query = query.filter(EventRecord.severity == severity)
            if status is not None:
                query = query.filter(EventRecord.status == status)
            if camera_id is not None:
                query = query.filter(EventRecord.camera_id == camera_id)
            if created_after is not None:
                query = query.filter(EventRecord.created_at >= created_after)
            if created_before is not None:
                query = query.filter(EventRecord.created_at <= created_before)
            return query.order_by(EventRecord.created_at.desc()).all()

    def list_events_with_id_greater_than(self, last_id: int) -> list[EventRecord]:
        with self._session_factory() as session:
            return (
                session.query(EventRecord)
                .filter(EventRecord.id > last_id)
                .order_by(EventRecord.id.asc())
                .all()
            )

    def list_events_older_than(self, cutoff_created_at: float) -> list[EventRecord]:
        with self._session_factory() as session:
            return (
                session.query(EventRecord)
                .filter(EventRecord.created_at < cutoff_created_at)
                .filter(EventRecord.snapshot_path.is_not(None))
                .all()
            )

    def timeout_new_events_created_before(
        self, cutoff_created_at: float, now: float | None = None
    ) -> list[int]:
        """`cutoff`tan once olusturulup hala YENI olan olaylari ZAMAN_ASIMI yapar.

        Kayitlar silinmez (CLAUDE.md Bolum 4, durum makinesi). Gecis yapilan
        olay id'lerini dondurur."""
        with self._session_factory() as session:
            records = (
                session.query(EventRecord)
                .filter(EventRecord.status == EventStatus.NEW.value)
                .filter(EventRecord.created_at < cutoff_created_at)
                .all()
            )
            for record in records:
                record.status = EventStatus.TIMED_OUT.value
                session.add(
                    OutboxRecord(
                        event_id=record.id,
                        message_type=MSG_EVENT_STATUS_CHANGED,
                        created_at=time.time() if now is None else now,
                    )
                )
            session.commit()
            return [record.id for record in records]

    def list_open_events_for_camera(
        self, camera_id: str, created_after: float
    ) -> list[EventRecord]:
        """Bir kameranin `created_after`tan sonra olusmus, hala acik
        (YENI/INCELENIYOR) olaylari -- yeniden baslatmada cooldown geri yukleme icin."""
        open_statuses = [EventStatus.NEW.value, EventStatus.UNDER_REVIEW.value]
        with self._session_factory() as session:
            return (
                session.query(EventRecord)
                .filter(EventRecord.camera_id == camera_id)
                .filter(
                    or_(
                        EventRecord.last_seen_at > created_after,
                        (EventRecord.last_seen_at.is_(None))
                        & (EventRecord.created_at > created_after),
                    )
                )
                .filter(EventRecord.status.in_(open_statuses))
                .order_by(EventRecord.id.asc())
                .all()
            )

    def clear_snapshot_path(self, event_id: int) -> None:
        with self._session_factory() as session:
            record = session.get(EventRecord, event_id)
            if record is not None:
                record.snapshot_path = None
                session.commit()

    def list_pending_outbox(self, limit: int = 100) -> list[OutboxMessage]:
        with self._session_factory() as session:
            records = (
                session.query(OutboxRecord)
                .filter(OutboxRecord.published_at.is_(None))
                .order_by(OutboxRecord.id.asc())
                .limit(limit)
                .all()
            )
            return [OutboxMessage(r.id, r.event_id, r.message_type) for r in records]

    def list_outbox_after(self, after_id: int, limit: int = 100) -> list[OutboxMessage]:
        """`after_id`den sonraki tum outbox mesajlari (yayinlanmis olsun olmasin).

        Her WebSocket baglantisi kendi imlecini tutar; boylece ayni anda
        bagli birden fazla pano ayni mesaji alir."""
        with self._session_factory() as session:
            records = (
                session.query(OutboxRecord)
                .filter(OutboxRecord.id > after_id)
                .order_by(OutboxRecord.id.asc())
                .limit(limit)
                .all()
            )
            return [OutboxMessage(r.id, r.event_id, r.message_type) for r in records]

    def first_unpublished_outbox_id(self) -> int | None:
        """Henuz hicbir istemciye ulasmamis en eski mesajin id'si."""
        with self._session_factory() as session:
            record = (
                session.query(OutboxRecord.id)
                .filter(OutboxRecord.published_at.is_(None))
                .order_by(OutboxRecord.id.asc())
                .first()
            )
            return None if record is None else int(record[0])

    def last_outbox_id(self) -> int:
        with self._session_factory() as session:
            record = (
                session.query(OutboxRecord.id).order_by(OutboxRecord.id.desc()).first()
            )
            return 0 if record is None else int(record[0])

    def count_pending_outbox(self) -> int:
        with self._session_factory() as session:
            return (
                session.query(OutboxRecord)
                .filter(OutboxRecord.published_at.is_(None))
                .count()
            )

    def mark_outbox_published(self, outbox_id: int, published_at: float) -> None:
        with self._session_factory() as session:
            record = session.get(OutboxRecord, outbox_id)
            if record is not None and record.published_at is None:
                record.published_at = published_at
                session.commit()

    def upsert_runtime_status(self, status: RuntimeStatus) -> None:
        with self._session_factory() as session:
            record = session.get(RuntimeStatusRecord, status.camera_id)
            if record is None:
                record = RuntimeStatusRecord(camera_id=status.camera_id)
                session.add(record)
            record.pipeline_run_id = status.pipeline_run_id
            record.last_frame_at = status.last_frame_at
            record.frames_processed = status.frames_processed
            record.dropped_frames = status.dropped_frames
            record.last_inference_ms = status.last_inference_ms
            record.event_queue_depth = status.event_queue_depth
            record.event_write_failures = status.event_write_failures
            record.last_frame_latency_ms = status.last_frame_latency_ms
            record.load_shedding_active = status.load_shedding_active
            record.processing_ms = status.processing_ms
            record.updated_at = status.updated_at
            session.commit()

    def list_runtime_statuses(self) -> list[RuntimeStatus]:
        with self._session_factory() as session:
            records = (
                session.query(RuntimeStatusRecord)
                .order_by(RuntimeStatusRecord.camera_id)
                .all()
            )
            return [
                RuntimeStatus(
                    camera_id=record.camera_id,
                    pipeline_run_id=record.pipeline_run_id,
                    last_frame_at=record.last_frame_at,
                    frames_processed=record.frames_processed,
                    dropped_frames=record.dropped_frames,
                    last_inference_ms=record.last_inference_ms,
                    event_queue_depth=record.event_queue_depth,
                    updated_at=record.updated_at,
                    event_write_failures=record.event_write_failures,
                    last_frame_latency_ms=record.last_frame_latency_ms,
                    load_shedding_active=bool(record.load_shedding_active),
                    processing_ms=record.processing_ms,
                )
                for record in records
            ]

    def count_events(self) -> list[EventCount]:
        """Kamera / tur / durum kirilimli olay sayilari (/metrics icin)."""
        with self._session_factory() as session:
            rows = (
                session.query(
                    EventRecord.camera_id,
                    EventRecord.event_type,
                    EventRecord.status,
                    func.count(EventRecord.id),
                )
                .group_by(EventRecord.camera_id, EventRecord.event_type, EventRecord.status)
                .all()
            )
            return [EventCount(camera, etype, status, int(n)) for camera, etype, status, n in rows]

    def delivery_latencies(self, since: float, limit: int = 1000) -> list[float]:
        """Olayin pipeline'da olusmasindan panoya (WebSocket) ulasmasina kadar
        gecen sureler (sn), `since` sonrasi iletilen yeni olay mesajlari icin."""
        with self._session_factory() as session:
            rows = (
                session.query(OutboxRecord.published_at, EventRecord.created_at)
                .join(EventRecord, EventRecord.id == OutboxRecord.event_id)
                .filter(
                    OutboxRecord.message_type == MSG_EVENT_CREATED,
                    OutboxRecord.published_at.is_not(None),
                    OutboxRecord.published_at >= since,
                )
                .order_by(OutboxRecord.id.desc())
                .limit(limit)
                .all()
            )
            return [max(0.0, float(published) - float(created)) for published, created in rows]

    def log_audit(
        self,
        user: str,
        action: str,
        event_id: int | None,
        timestamp: float,
        meta: dict | None = None,
    ) -> int:
        with self._session_factory() as session:
            record = AuditLogRecord(
                user=user, action=action, event_id=event_id, timestamp=timestamp, meta=meta or {}
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record.id

    def list_audit_for_event(self, event_id: int, limit: int = 200) -> list[AuditLogRecord]:
        """Bir olayin islem gecmisi (en eskiden yeniye)."""
        with self._session_factory() as session:
            return (
                session.query(AuditLogRecord)
                .filter(AuditLogRecord.event_id == event_id)
                .order_by(AuditLogRecord.timestamp, AuditLogRecord.id)
                .limit(limit)
                .all()
            )

    def create_user(self, username: str, role: str, api_key_hash: str) -> int:
        with self._session_factory() as session:
            record = UserRecord(username=username, role=role, api_key_hash=api_key_hash)
            session.add(record)
            session.commit()
            session.refresh(record)
            return record.id

    def list_users(self) -> list[UserRecord]:
        with self._session_factory() as session:
            return session.query(UserRecord).order_by(UserRecord.id).all()

    def get_user_by_username(self, username: str) -> UserRecord | None:
        with self._session_factory() as session:
            return session.query(UserRecord).filter(UserRecord.username == username).first()

    def rotate_user_api_key(self, username: str, api_key_hash: str, rotated_at: float) -> bool:
        """Kullanicinin anahtarini degistirir; eski anahtar aninda gecersizlesir."""
        with self._session_factory() as session:
            record = session.query(UserRecord).filter(UserRecord.username == username).first()
            if record is None:
                return False
            record.api_key_hash = api_key_hash
            record.api_key_rotated_at = rotated_at
            session.commit()
            return True

    def get_user_by_api_key_hash(self, api_key_hash: str) -> UserRecord | None:
        with self._session_factory() as session:
            return (
                session.query(UserRecord)
                .filter(UserRecord.api_key_hash == api_key_hash)
                .first()
            )
