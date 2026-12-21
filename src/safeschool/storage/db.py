"""SQLAlchemy motoru, oturum fabrikasi ve ORM modelleri (CLAUDE.md Bolum 7).

Hicbir tabloda yuz, kimlik, ogrenci adi veya kalici kisi tanimlayicisi
bulunmaz; `track_ids` oturum-ici gecici ID'lerdir.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import (
    JSON,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class EventRecord(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_key: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(String, nullable=False)
    event_type: Mapped[str] = mapped_column(String, nullable=False)
    severity: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    started_at: Mapped[float] = mapped_column(Float, nullable=False)
    last_seen_at: Mapped[float] = mapped_column(Float, nullable=False)
    ended_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[float] = mapped_column(Float, nullable=False)
    updated_at: Mapped[float] = mapped_column(Float, nullable=False)
    zone_name: Mapped[str | None] = mapped_column(String, nullable=True)
    track_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False, default=list)
    snapshot_path: Mapped[str | None] = mapped_column(String, nullable=True)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    model_version: Mapped[str | None] = mapped_column(String, nullable=True)
    config_hash: Mapped[str | None] = mapped_column(String, nullable=True)
    zone_version: Mapped[str | None] = mapped_column(String, nullable=True)
    pipeline_run_id: Mapped[str | None] = mapped_column(String, nullable=True)


class OutboxRecord(Base):
    """DB transaction'i icinde olusup API dispatcher tarafindan yayinlanan olaylar."""

    __tablename__ = "event_outbox"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), nullable=False)
    message_type: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[float] = mapped_column(Float, nullable=False)
    # En az bir canli istemciye iletildigi an; NULL = henuz kimseye ulasmadi.
    published_at: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)


class RuntimeStatusRecord(Base):
    """Pipeline'in kamera bazli son saglik/performans anlik goruntusu."""

    __tablename__ = "runtime_status"

    camera_id: Mapped[str] = mapped_column(String, primary_key=True)
    pipeline_run_id: Mapped[str] = mapped_column(String, nullable=False)
    last_frame_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    frames_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dropped_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_inference_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    event_queue_depth: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    event_write_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Kare alimindan (monotonik) islemenin bitisine kadar gecen sure.
    last_frame_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[float] = mapped_column(Float, nullable=False)


class AuditLogRecord(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"), nullable=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    meta: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)


class UserRecord(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    api_key_hash: Mapped[str] = mapped_column(String, nullable=False)


# Pipeline, API ve panel ayni SQLite dosyasina ayri sureclerden erisir.
# WAL modu okuyuculari yazicidan bagimsiz kilar; busy_timeout ise kisa
# yazma cakismalarinda hemen "database is locked" yerine bekletir.
_SQLITE_BUSY_TIMEOUT_MS = 5000


def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
    cursor.close()


def _migrate_event_columns(engine: Engine) -> None:
    """Eski prototip DB'lerine yikici olmayan ek kolon gecisi uygular.

    Proje henüz tek makine prototipi oldugu icin Alembic bagimliligi eklemek
    yerine sadece geriye uyumlu, additive SQLite gecisleri burada tutulur.
    Yeni kurulumlarda `create_all` zaten tum alanlari olusturur.
    """
    tables = set(inspect(engine).get_table_names())
    if "events" not in tables:
        return
    existing = {column["name"] for column in inspect(engine).get_columns("events")}
    additions = {
        "event_key": "VARCHAR",
        "last_seen_at": "FLOAT",
        "updated_at": "FLOAT",
        "model_version": "VARCHAR",
        "config_hash": "VARCHAR",
        "zone_version": "VARCHAR",
        "pipeline_run_id": "VARCHAR",
    }
    with engine.begin() as connection:
        for name, sql_type in additions.items():
            if name not in existing:
                connection.execute(text(f"ALTER TABLE events ADD COLUMN {name} {sql_type}"))
        # Eski satirlar kalici key ve zaman alanlari tasimiyordu. Deterministik
        # bir key atanir: yeniden baslatmada geri yuklenen eski olaylar da
        # `update_event_from_domain` ile ayni satira yazilabilir.
        connection.execute(
            text("UPDATE events SET event_key = 'legacy-' || id WHERE event_key IS NULL")
        )
        connection.execute(
            text(
                "UPDATE events SET last_seen_at = COALESCE(ended_at, created_at) "
                "WHERE last_seen_at IS NULL"
            )
        )
        connection.execute(
            text("UPDATE events SET updated_at = created_at WHERE updated_at IS NULL")
        )
        connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_events_event_key "
                "ON events (event_key)"
            )
        )


def _migrate_runtime_status_columns(engine: Engine) -> None:
    tables = set(inspect(engine).get_table_names())
    if "runtime_status" not in tables:
        return
    existing = {column["name"] for column in inspect(engine).get_columns("runtime_status")}
    additions = {
        "event_write_failures": "INTEGER NOT NULL DEFAULT 0",
        "last_frame_latency_ms": "FLOAT",
    }
    with engine.begin() as connection:
        for name, sql_type in additions.items():
            if name not in existing:
                connection.execute(
                    text(f"ALTER TABLE runtime_status ADD COLUMN {name} {sql_type}")
                )


def create_engine_for(db_path: str) -> Engine:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")
    event.listen(engine, "connect", _configure_sqlite_connection)
    Base.metadata.create_all(engine)
    _migrate_event_columns(engine)
    _migrate_runtime_status_columns(engine)
    return engine


def create_session_factory(db_path: str) -> sessionmaker[Session]:
    return sessionmaker(bind=create_engine_for(db_path))
