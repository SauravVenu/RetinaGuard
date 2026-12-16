"""Initial hospitals, doctors, and revoked_tokens schema for Phase 9 auth.

Revision ID: 0001_initial_auth
Revises:
Create Date: 2026-12-16
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_auth"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "hospitals",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_hospitals_code", "hospitals", ["code"], unique=True)

    op.create_table(
        "doctors",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "hospital_id",
            sa.String(length=36),
            sa.ForeignKey("hospitals.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("hospital_login_id", sa.String(length=128), nullable=False),
        sa.Column("full_name", sa.String(length=200), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("password_hash", sa.String(length=512), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False, server_default="doctor"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column(
            "approved_by_doctor_id",
            sa.String(length=36),
            sa.ForeignKey("doctors.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("hospital_id", "hospital_login_id", name="uq_doctors_hospital_login"),
        sa.CheckConstraint("role IN ('doctor', 'hospital_admin')", name="ck_doctors_valid_role"),
        sa.CheckConstraint(
            "status IN ('pending', 'active', 'disabled')", name="ck_doctors_valid_status"
        ),
    )
    op.create_index("ix_doctors_hospital_id", "doctors", ["hospital_id"])
    op.create_index("ix_doctors_hospital_login_id", "doctors", ["hospital_login_id"])
    op.create_index("ix_doctors_hospital_status", "doctors", ["hospital_id", "status"])

    op.create_table(
        "revoked_tokens",
        sa.Column("jti", sa.String(length=64), primary_key=True),
        sa.Column(
            "doctor_id",
            sa.String(length=36),
            sa.ForeignKey("doctors.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_revoked_tokens_doctor_id", "revoked_tokens", ["doctor_id"])


def downgrade() -> None:
    op.drop_index("ix_revoked_tokens_doctor_id", table_name="revoked_tokens")
    op.drop_table("revoked_tokens")
    op.drop_index("ix_doctors_hospital_status", table_name="doctors")
    op.drop_index("ix_doctors_hospital_login_id", table_name="doctors")
    op.drop_index("ix_doctors_hospital_id", table_name="doctors")
    op.drop_table("doctors")
    op.drop_index("ix_hospitals_code", table_name="hospitals")
    op.drop_table("hospitals")
