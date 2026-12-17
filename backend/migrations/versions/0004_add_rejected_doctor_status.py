"""Add 'rejected' doctor approval status to doctors.ck_doctors_valid_status.

Revision ID: 0004_rejected_doctor_status
Revises: 0003_original_image_ref
Create Date: 2026-12-17
"""

from __future__ import annotations

from alembic import op

revision = "0004_rejected_doctor_status"
down_revision = "0003_original_image_ref"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("doctors") as batch_op:
        batch_op.drop_constraint("ck_doctors_valid_status", type_="check")
        batch_op.create_check_constraint(
            "ck_doctors_valid_status",
            "status IN ('pending', 'active', 'rejected', 'disabled')",
        )


def downgrade() -> None:
    with op.batch_alter_table("doctors") as batch_op:
        batch_op.drop_constraint("ck_doctors_valid_status", type_="check")
        batch_op.create_check_constraint(
            "ck_doctors_valid_status",
            "status IN ('pending', 'active', 'disabled')",
        )
