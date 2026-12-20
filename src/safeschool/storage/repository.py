"""events/audit_log/users icin repository katmani.

CLAUDE.md Bolum 4: "Repository katmani disindaki kod dogrudan SQL yazmaz."
Bu dosyanin disinda hicbir modul SQLAlchemy sorgusu calistirmamalidir.
"""

from __future__ import annotations

from sqlalchemy.orm import Session, sessionmaker

from safeschool.alerts.models import Event, EventStatus
from safeschool.storage.db import AuditLogRecord, EventRecord, UserRecord


class Repository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_event(self, event: Event, snapshot_path: str | None, created_at: float) -> int:
        with self._session_factory() as session:
            record = EventRecord(
                camera_id=event.camera_id,
                event_type=event.event_type.value,
                severity=event.severity.value,
                status=event.status.value,
                score=event.score,
                started_at=event.started_at,
                ended_at=None,
                created_at=created_at,
                zone_name=event.zone_name,
                track_ids=list(event.track_ids),
                snapshot_path=snapshot_path,
                details=dict(event.details),
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record.id

    def update_event_status(self, event_id: int, status: str) -> None:
        with self._session_factory() as session:
            record = session.get(EventRecord, event_id)
            if record is None:
                raise ValueError(f"Olay bulunamadi: {event_id}")
            record.status = status
            session.commit()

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

    def timeout_new_events_created_before(self, cutoff_created_at: float) -> list[int]:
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
                .filter(EventRecord.created_at > created_after)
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

    def get_user_by_api_key_hash(self, api_key_hash: str) -> UserRecord | None:
        with self._session_factory() as session:
            return (
                session.query(UserRecord)
                .filter(UserRecord.api_key_hash == api_key_hash)
                .first()
            )
