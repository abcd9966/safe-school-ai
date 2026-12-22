"""Taban sema (commit 9bd69be): events, event_outbox, runtime_status, audit_log, users.

Alembic'ten once olusturulmus DB'lerde de calisir (idempotent): eksik tablolar
olusturulur, eski `events` / `runtime_status` tablolarina eksik kolonlar
yikici olmadan eklenir ve eski satirlar doldurulur.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-22
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def _tables() -> set[str]:
    return set(sa.inspect(op.get_bind()).get_table_names())


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def _indexes(table: str) -> set[str]:
    return {index["name"] for index in sa.inspect(op.get_bind()).get_indexes(table)}


def upgrade() -> None:
    tables = _tables()
    if "events" not in tables:
        op.create_table(
            "events",
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("event_key", sa.String, nullable=False),
            sa.Column("camera_id", sa.String, nullable=False),
            sa.Column("event_type", sa.String, nullable=False),
            sa.Column("severity", sa.String, nullable=False),
            sa.Column("status", sa.String, nullable=False),
            sa.Column("score", sa.Float, nullable=False),
            sa.Column("started_at", sa.Float, nullable=False),
            sa.Column("last_seen_at", sa.Float, nullable=False),
            sa.Column("ended_at", sa.Float, nullable=True),
            sa.Column("created_at", sa.Float, nullable=False),
            sa.Column("updated_at", sa.Float, nullable=False),
            sa.Column("zone_name", sa.String, nullable=True),
            sa.Column("track_ids", sa.JSON, nullable=False),
            sa.Column("snapshot_path", sa.String, nullable=True),
            sa.Column("details", sa.JSON, nullable=False),
            sa.Column("model_version", sa.String, nullable=True),
            sa.Column("config_hash", sa.String, nullable=True),
            sa.Column("zone_version", sa.String, nullable=True),
            sa.Column("pipeline_run_id", sa.String, nullable=True),
        )
    else:
        # Eski prototip DB'leri: additive kolonlar + deterministik doldurma.
        existing = _columns("events")
        additions = {
            "event_key": sa.String,
            "last_seen_at": sa.Float,
            "updated_at": sa.Float,
            "model_version": sa.String,
            "config_hash": sa.String,
            "zone_version": sa.String,
            "pipeline_run_id": sa.String,
        }
        for name, column_type in additions.items():
            if name not in existing:
                op.add_column("events", sa.Column(name, column_type, nullable=True))
        op.execute(
            "UPDATE events SET event_key = 'legacy-' || CAST(id AS VARCHAR) "
            "WHERE event_key IS NULL"
        )
        op.execute(
            "UPDATE events SET last_seen_at = COALESCE(ended_at, created_at) "
            "WHERE last_seen_at IS NULL"
        )
        op.execute("UPDATE events SET updated_at = created_at WHERE updated_at IS NULL")
    if "ix_events_event_key" not in _indexes("events"):
        op.create_index("ix_events_event_key", "events", ["event_key"], unique=True)

    if "event_outbox" not in tables:
        op.create_table(
            "event_outbox",
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("event_id", sa.Integer, sa.ForeignKey("events.id"), nullable=False),
            sa.Column("message_type", sa.String, nullable=False),
            sa.Column("created_at", sa.Float, nullable=False),
            sa.Column("published_at", sa.Float, nullable=True),
        )
    if "ix_event_outbox_published_at" not in _indexes("event_outbox"):
        op.create_index("ix_event_outbox_published_at", "event_outbox", ["published_at"])

    if "runtime_status" not in tables:
        op.create_table(
            "runtime_status",
            sa.Column("camera_id", sa.String, primary_key=True),
            sa.Column("pipeline_run_id", sa.String, nullable=False),
            sa.Column("last_frame_at", sa.Float, nullable=True),
            sa.Column("frames_processed", sa.Integer, nullable=False, server_default="0"),
            sa.Column("dropped_frames", sa.Integer, nullable=False, server_default="0"),
            sa.Column("last_inference_ms", sa.Float, nullable=True),
            sa.Column("event_queue_depth", sa.Integer, nullable=False, server_default="0"),
            sa.Column("event_write_failures", sa.Integer, nullable=False, server_default="0"),
            sa.Column("last_frame_latency_ms", sa.Float, nullable=True),
            sa.Column("updated_at", sa.Float, nullable=False),
        )
    else:
        existing = _columns("runtime_status")
        if "event_write_failures" not in existing:
            op.add_column(
                "runtime_status",
                sa.Column("event_write_failures", sa.Integer, nullable=False, server_default="0"),
            )
        if "last_frame_latency_ms" not in existing:
            op.add_column(
                "runtime_status", sa.Column("last_frame_latency_ms", sa.Float, nullable=True)
            )

    if "audit_log" not in tables:
        op.create_table(
            "audit_log",
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("user", sa.String, nullable=False),
            sa.Column("action", sa.String, nullable=False),
            sa.Column("event_id", sa.Integer, sa.ForeignKey("events.id"), nullable=True),
            sa.Column("timestamp", sa.Float, nullable=False),
            sa.Column("meta", sa.JSON, nullable=False),
        )

    if "users" not in tables:
        op.create_table(
            "users",
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("username", sa.String, nullable=False, unique=True),
            sa.Column("role", sa.String, nullable=False),
            sa.Column("api_key_hash", sa.String, nullable=False),
        )


def downgrade() -> None:
    for table in ("users", "audit_log", "runtime_status", "event_outbox", "events"):
        op.drop_table(table)
