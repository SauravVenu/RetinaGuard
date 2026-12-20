"""Phase 9: PostgreSQL-compatible SQLAlchemy 2.x models for hospitals, doctors, patients, and screenings."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
import uuid

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db import Base

VALID_DOCTOR_ROLES = ("doctor", "hospital_admin")
VALID_DOCTOR_STATUSES = ("pending", "active", "rejected", "disabled")
VALID_PATIENT_SEXES = ("Female", "Male", "Other")
VALID_EYE_OPTIONS = ("Right Eye (OD)", "Left Eye (OS)", "Both / Unspecified")
VALID_SCREENING_STATUSES = ("completed", "reviewed", "archived")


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
    patients: Mapped[list["Patient"]] = relationship(
        "Patient",
        back_populates="hospital",
        cascade="all, delete-orphan",
    )
    screenings: Mapped[list["ScreeningRecord"]] = relationship(
        "ScreeningRecord",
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
            "status IN ('pending', 'active', 'rejected', 'disabled')",
            name="ck_doctors_valid_status",
        ),
        Index("ix_doctors_hospital_status", "hospital_id", "status"),
        Index(
            "uq_doctors_login_id_lower",
            text("lower(hospital_login_id)"),
            unique=True,
        ),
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


class Patient(Base):
    """Hospital-scoped patient record storing only minimal screening identifiers."""

    __tablename__ = "patients"
    __table_args__ = (
        UniqueConstraint(
            "hospital_id",
            "hospital_patient_id",
            name="uq_patients_hospital_patient_id",
        ),
        CheckConstraint(
            "age IS NULL OR (age >= 1 AND age <= 120)",
            name="ck_patients_valid_age",
        ),
        CheckConstraint(
            "sex IS NULL OR sex IN ('Female', 'Male', 'Other')",
            name="ck_patients_valid_sex",
        ),
        Index("ix_patients_hospital_created", "hospital_id", "created_at"),
        Index("ix_patients_hospital_name", "hospital_id", "full_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    hospital_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("hospitals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_by_doctor_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    hospital_patient_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sex: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    hospital: Mapped[Hospital] = relationship("Hospital", back_populates="patients")
    screenings: Mapped[list["ScreeningRecord"]] = relationship(
        "ScreeningRecord",
        back_populates="patient",
        cascade="all, delete-orphan",
    )


class ScreeningRecord(Base):
    """Persistent diabetic retinopathy screening record (no raw image binaries stored)."""

    __tablename__ = "screening_records"
    __table_args__ = (
        CheckConstraint(
            "predicted_grade >= 0 AND predicted_grade <= 4",
            name="ck_screenings_valid_grade",
        ),
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_screenings_valid_confidence",
        ),
        CheckConstraint(
            "eye IN ('Right Eye (OD)', 'Left Eye (OS)', 'Both / Unspecified')",
            name="ck_screenings_valid_eye",
        ),
        CheckConstraint(
            "status IN ('completed', 'reviewed', 'archived')",
            name="ck_screenings_valid_status",
        ),
        Index("ix_screenings_hospital_screened_at", "hospital_id", "screened_at"),
        Index("ix_screenings_patient_screened_at", "patient_id", "screened_at"),
        Index("ix_screenings_hospital_doctor", "hospital_id", "doctor_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    reference_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    hospital_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("hospitals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    patient_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    doctor_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    eye: Mapped[str] = mapped_column(String(32), nullable=False, default="Right Eye (OD)")
    screened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    predicted_grade: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    model_architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    is_uncertain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    uncertainty_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    quality_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    quality_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    # Private storage path references only (never raw binaries or public URLs)
    original_image_storage_ref: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    gradcam_storage_ref: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    report_storage_ref: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    original_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    doctor_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    clinician_reviewed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    clinician_reviewed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reviewed_by_doctor_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    hospital: Mapped[Hospital] = relationship("Hospital", back_populates="screenings")
    patient: Mapped[Patient] = relationship("Patient", back_populates="screenings")
