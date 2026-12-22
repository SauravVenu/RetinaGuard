"""Add reviewed_by_doctor_id to screening_records for persistent reviewer attribution.

Revision ID: 0006_add_reviewed_by_doctor_id
Revises: 0005_unique_doctor_id
Create Date: 2026-12-20

Safety notes:
- Strictly additive, nullable column: preserves all existing screening records.
- Historical reviewed records remain NULL for reviewed_by_doctor_id where the
  actual reviewing doctor cannot be established (never arbitrarily assigned).
- Original performing-doctor identity (doctor_id) is never modified.
- Fully reversible via downgrade().
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0006_add_reviewed_by_doctor_id"
down_revision = "0005_unique_doctor_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("screening_records", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("reviewed_by_doctor_id", sa.String(length=36), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_screening_records_reviewed_by_doctor_id",
            "doctors",
            ["reviewed_by_doctor_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            "ix_screening_records_reviewed_by_doctor_id",
            ["reviewed_by_doctor_id"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("screening_records", schema=None) as batch_op:
        batch_op.drop_index("ix_screening_records_reviewed_by_doctor_id")
        batch_op.drop_constraint(
            "fk_screening_records_reviewed_by_doctor_id",
            type_="foreignkey",
        )
        batch_op.drop_column("reviewed_by_doctor_id")
