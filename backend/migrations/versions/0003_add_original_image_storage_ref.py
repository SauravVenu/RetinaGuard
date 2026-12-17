"""Add original_image_storage_ref column to screening_records.

Revision ID: 0003_original_image_ref
Revises: 0002_patients_and_screenings
Create Date: 2026-12-17
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0003_original_image_ref"
down_revision = "0002_patients_and_screenings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "screening_records",
        sa.Column("original_image_storage_ref", sa.String(length=512), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("screening_records", "original_image_storage_ref")
