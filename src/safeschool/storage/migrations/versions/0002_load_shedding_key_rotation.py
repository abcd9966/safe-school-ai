"""runtime_status: yuk politikasi alanlari; users: anahtar dondurme zamani.

Revision ID: 0002_load_shedding_key_rotation
Revises: 0001_baseline
Create Date: 2026-12-22
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_load_shedding_key_rotation"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    # Idempotent: kolon zaten varsa (yarim kalmis eski gecis) tekrar eklenmez.
    runtime = _columns("runtime_status")
    new_runtime = [
        column
        for column in (
            sa.Column(
                "load_shedding_active", sa.Boolean, nullable=False, server_default=sa.false()
            ),
            sa.Column("processing_ms", sa.Float, nullable=True),
        )
        if column.name not in runtime
    ]
    if new_runtime:
        with op.batch_alter_table("runtime_status") as batch:
            for column in new_runtime:
                batch.add_column(column)
    if "api_key_rotated_at" not in _columns("users"):
        with op.batch_alter_table("users") as batch:
            batch.add_column(sa.Column("api_key_rotated_at", sa.Float, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.drop_column("api_key_rotated_at")
    with op.batch_alter_table("runtime_status") as batch:
        batch.drop_column("processing_ms")
        batch.drop_column("load_shedding_active")
