"""SQLAlchemy motoru, oturum fabrikasi ve ORM modelleri (CLAUDE.md Bolum 7).

Sema degisiklikleri Alembic gecisleriyle (storage/migrations/versions) yapilir;
yeni kolon eklerken ORM modeliyle birlikte yeni bir gecis dosyasi yazilir
(`python scripts/db_migrate.py revision -m "..." --autogenerate`). SQLite
varsayilandir; `storage.db_url` ile PostgreSQL secilebilir.

Hicbir tabloda yuz, kimlik, ogrenci adi veya kalici kisi tanimlayicisi
bulunmaz; `track_ids` oturum-ici gecici ID'lerdir.
"""

from __future__ import annotations

import threading
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import (
    JSON,
    Boolean,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class EventRecord(Base):
    __tablename__ = "events"
    # Tekillik indeksle saglanir (eski DB'lere ALTER ile eklenebilen tek yol).
    __table_args__ = (Index("ix_events_event_key", "event_key", unique=True),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_key: Mapped[str] = mapped_column(String, nullable=False)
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
    # Yuk politikasi: seyreklesme aktif mi ve ortalama kare isleme suresi.
    load_shedding_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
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
    # Son anahtar dondurme zamani (None: olusturuldugundan beri ayni anahtar).
    api_key_rotated_at: Mapped[float | None] = mapped_column(Float, nullable=True)


# Pipeline, API ve panel ayni SQLite dosyasina ayri sureclerden erisir.
# WAL modu okuyuculari yazicidan bagimsiz kilar; busy_timeout ise kisa
# yazma cakismalarinda hemen "database is locked" yerine bekletir.
_SQLITE_BUSY_TIMEOUT_MS = 5000


def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
    cursor.close()


_MIGRATIONS_DIR = Path(__file__).with_name("migrations")
_UPGRADED: set[str] = set()
_UPGRADE_LOCK = threading.Lock()


def alembic_config(url: str | None = None) -> AlembicConfig:
    """Programatik Alembic ayari (alembic.ini gerekmez)."""
    config = AlembicConfig()
    config.set_main_option("script_location", str(_MIGRATIONS_DIR))
    if url is not None:
        config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def upgrade_database(engine: Engine) -> None:
    """Semayi son Alembic surumune getirir.

    Alembic'ten once olusturulmus DB'ler de desteklenir: taban gecis idempotenttir
    (eksik tablo/kolon eklenir, mevcut veri korunur). Ayni surecte ayni DB icin
    yalnizca bir kez calisir."""
    key = engine.url.render_as_string(hide_password=False)
    with _UPGRADE_LOCK:
        if key in _UPGRADED and key != "sqlite:///:memory:":
            return
        config = alembic_config()
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        _UPGRADED.add(key)


def database_url(db: str) -> str:
    """`--db` degeri bir SQLAlchemy URL'i ("://" icerir) ya da SQLite dosya yoludur."""
    if "://" in db:
        return db
    if db != ":memory:":
        Path(db).parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db}"


def create_engine_for(db: str) -> Engine:
    url = database_url(db)
    engine = create_engine(url, pool_pre_ping=not url.startswith("sqlite"))
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _configure_sqlite_connection)
    upgrade_database(engine)
    return engine


def create_session_factory(db: str) -> sessionmaker[Session]:
    return sessionmaker(bind=create_engine_for(db))
