"""Phase 9: PostgreSQL-compatible SQLAlchemy 2.x models for hospitals and doctors."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
import uuid

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db import Base

VALID_DOCTOR_ROLES = ("doctor", "hospital_admin")
VALID_DOCTOR_STATUSES = ("pending", "active", "disabled")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Hospital(Base):
    """Hospital or clinical ophthalmology center tenant."""

    __tablename__ = "hospitals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    doctors: Mapped[list["Doctor"]] = relationship(
        "Doctor",
        back_populates="hospital",
        cascade="all, delete-orphan",
    )


class Doctor(Base):
    """Hospital-scoped clinician or hospital administrator account."""

    __tablename__ = "doctors"
    __table_args__ = (
        UniqueConstraint("hospital_id", "hospital_login_id", name="uq_doctors_hospital_login"),
        CheckConstraint(
            "role IN ('doctor', 'hospital_admin')",
            name="ck_doctors_valid_role",
        ),
        CheckConstraint(
            "status IN ('pending', 'active', 'disabled')",
            name="ck_doctors_valid_status",
        ),
        Index("ix_doctors_hospital_status", "hospital_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    hospital_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("hospitals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    hospital_login_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="doctor")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    approved_by_doctor_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
    )
    approved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    hospital: Mapped[Hospital] = relationship("Hospital", back_populates="doctors")


class RevokedToken(Base):
    """Server-side JWT revocation registry for explicit logout and session invalidation."""

    __tablename__ = "revoked_tokens"

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    doctor_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("doctors.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
