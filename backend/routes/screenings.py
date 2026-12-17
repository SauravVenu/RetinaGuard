"""Phase 9 Step B: Hospital-scoped screening record persistence routes."""

from __future__ import annotations

from datetime import datetime, timezone
import posixpath
import re
from typing import Any, Optional
from urllib.parse import unquote
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.auth import get_current_doctor
from backend.db import get_db
from backend.models import (
    Doctor,
    Patient,
    ScreeningRecord,
    VALID_EYE_OPTIONS,
    VALID_SCREENING_STATUSES,
)
from backend.schemas import (
    ClassProbability,
    ScreeningCreateRequest,
    ScreeningRecordResponse,
    ScreeningUpdateRequest,
)

router = APIRouter(prefix="/screenings", tags=["screenings"])

MAX_REFERENCE_ID_RETRIES = 5
SAFE_STORAGE_PATH_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")


def generate_screening_reference() -> str:
    now = datetime.now(timezone.utc)
    suffix = uuid.uuid4().hex[:12].upper()
    return f"RG-{now.strftime('%Y%m%d')}-{suffix}"


def _is_reference_id_collision(exc: IntegrityError) -> bool:
    msg = str(getattr(exc, "orig", exc)).lower()
    return "reference_id" in msg or "ix_screening_records_reference_id" in msg


def _commit_screening_with_reference_retry(db: Session, record: ScreeningRecord) -> ScreeningRecord:
    """Commit a ScreeningRecord with bounded retry on reference_id uniqueness collisions."""
    for attempt in range(MAX_REFERENCE_ID_RETRIES):
        try:
            db.add(record)
            db.commit()
            db.refresh(record)
            return record
        except IntegrityError as exc:
            db.rollback()
            if _is_reference_id_collision(exc) and attempt < MAX_REFERENCE_ID_RETRIES - 1:
                record.reference_id = generate_screening_reference()
                continue
            raise
    raise RuntimeError("Exhausted screening reference_id retry attempts.")


def validate_eye_value(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned not in VALID_EYE_OPTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid eye value. Allowed values: {', '.join(VALID_EYE_OPTIONS)}.",
        )
    return cleaned


def validate_status_value(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned not in VALID_SCREENING_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid screening status. Allowed values: {', '.join(VALID_SCREENING_STATUSES)}.",
        )
    return cleaned


def validate_private_storage_ref(
    raw: Optional[str],
    field_name: str,
    *,
    expected_hospital_id: str,
) -> Optional[str]:
    """Allow strictly normalized relative storage paths under hospitals/{expected_hospital_id}/."""
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip()
    decoded_once = unquote(cleaned)
    decoded_twice = unquote(decoded_once)

    for candidate in (cleaned, decoded_once, decoded_twice):
        lower = candidate.lower()
        if (
            "://" in lower
            or lower.startswith(("http:", "https:", "data:", "blob:", "file:", "javascript:"))
            or "\\" in candidate
            or "\x00" in candidate
            or candidate.startswith("/")
            or "//" in candidate
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"{field_name} must be a relative private storage path under your hospital namespace.",
            )
        segments = candidate.split("/")
        if any(seg in ("", ".", "..") for seg in segments):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"{field_name} contains invalid or traversal path segments.",
            )

    if not SAFE_STORAGE_PATH_PATTERN.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{field_name} contains disallowed characters.",
        )

    normalized = posixpath.normpath(cleaned)
    expected_prefix = f"hospitals/{expected_hospital_id}/"
    if not normalized.startswith(expected_prefix) or len(normalized) <= len(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{field_name} must reside under the authenticated hospital's private namespace.",
        )
    return normalized


def serialize_screening_record(
    rec: ScreeningRecord,
    *,
    patient: Patient,
    doctor_name: Optional[str] = None,
) -> ScreeningRecordResponse:
    probs = [ClassProbability(**item) for item in (rec.probabilities_json or [])]
    return ScreeningRecordResponse(
        id=rec.id,
        reference_id=rec.reference_id,
        hospital_id=rec.hospital_id,
        patient_id=rec.patient_id,
        patient_name=patient.full_name,
        hospital_patient_id=patient.hospital_patient_id,
        patient_age=patient.age,
        patient_sex=patient.sex,
        doctor_id=rec.doctor_id,
        doctor_name=doctor_name,
        eye=rec.eye,
        screened_at=rec.screened_at.isoformat(),
        predicted_grade=rec.predicted_grade,
        predicted_label=rec.predicted_label,
        confidence=rec.confidence,
        probabilities=probs,
        model_architecture=rec.model_architecture,
        model_version=rec.model_version,
        status=rec.status,
        is_uncertain=rec.is_uncertain,
        uncertainty=rec.uncertainty_json,
        quality_passed=rec.quality_passed,
        quality=rec.quality_json,
        gradcam_storage_ref=rec.gradcam_storage_ref,
        report_storage_ref=rec.report_storage_ref,
        original_filename=rec.original_filename,
        doctor_note=rec.doctor_note,
        clinician_reviewed=rec.clinician_reviewed,
        clinician_reviewed_at=(
            rec.clinician_reviewed_at.isoformat() if rec.clinician_reviewed_at else None
        ),
        created_at=rec.created_at.isoformat(),
        updated_at=rec.updated_at.isoformat(),
    )


def create_screening_from_prediction(
    db: Session,
    *,
    doctor: Doctor,
    patient: Patient,
    prediction_result: dict[str, Any],
    eye: str = "Right Eye (OD)",
    original_filename: Optional[str] = None,
) -> ScreeningRecord:
    """Persist a ScreeningRecord directly from a predictor output dict (no raw images stored)."""
    model_info = prediction_result.get("model_info") or {}
    uncertainty = prediction_result.get("uncertainty") or {}
    quality = prediction_result.get("quality") or {}

    record = ScreeningRecord(
        reference_id=generate_screening_reference(),
        hospital_id=doctor.hospital_id,
        patient_id=patient.id,
        doctor_id=doctor.id,
        eye=validate_eye_value(eye),
        predicted_grade=int(prediction_result["predicted_grade"]),
        predicted_label=str(prediction_result["predicted_label"]),
        confidence=float(prediction_result["confidence"]),
        probabilities_json=list(prediction_result["probabilities"]),
        model_architecture=str(model_info.get("architecture", "efficientnet_b0")),
        model_version=str(model_info.get("checkpoint_name") or model_info.get("version") or "baseline_v1"),
        status="completed",
        is_uncertain=bool(uncertainty.get("is_uncertain", False)),
        uncertainty_json=uncertainty if isinstance(uncertainty, dict) else None,
        quality_passed=bool(quality.get("passed", True)),
        quality_json=quality if isinstance(quality, dict) else None,
        gradcam_storage_ref=None,
        report_storage_ref=None,
        original_filename=(original_filename[:255] if original_filename else None),
        doctor_note="",
        clinician_reviewed=False,
    )
    return _commit_screening_with_reference_retry(db, record)


@router.post("", response_model=ScreeningRecordResponse, status_code=status.HTTP_201_CREATED)
def create_screening_record(
    payload: ScreeningCreateRequest,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> ScreeningRecordResponse:
    """Create a screening record linked strictly to a patient in the doctor's own hospital."""
    patient = db.execute(
        select(Patient).where(
            Patient.id == payload.patient_id,
            Patient.hospital_id == doctor.hospital_id,
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found in your hospital.",
        )

    cleaned_eye = validate_eye_value(payload.eye)
    cleaned_status = validate_status_value(payload.status)
    gradcam_ref = validate_private_storage_ref(
        payload.gradcam_storage_ref,
        "gradcam_storage_ref",
        expected_hospital_id=doctor.hospital_id,
    )
    report_ref = validate_private_storage_ref(
        payload.report_storage_ref,
        "report_storage_ref",
        expected_hospital_id=doctor.hospital_id,
    )

    record = ScreeningRecord(
        reference_id=generate_screening_reference(),
        hospital_id=doctor.hospital_id,
        patient_id=patient.id,
        doctor_id=doctor.id,
        eye=cleaned_eye,
        predicted_grade=payload.predicted_grade,
        predicted_label=payload.predicted_label.strip(),
        confidence=payload.confidence,
        probabilities_json=[p.model_dump() for p in payload.probabilities],
        model_architecture=payload.model_architecture.strip(),
        model_version=payload.model_version.strip() if payload.model_version else None,
        status=cleaned_status,
        is_uncertain=payload.is_uncertain,
        uncertainty_json=payload.uncertainty,
        quality_passed=payload.quality_passed,
        quality_json=payload.quality,
        gradcam_storage_ref=gradcam_ref,
        report_storage_ref=report_ref,
        original_filename=payload.original_filename.strip() if payload.original_filename else None,
        doctor_note=payload.doctor_note.strip(),
        clinician_reviewed=(cleaned_status == "reviewed"),
        clinician_reviewed_at=(datetime.now(timezone.utc) if cleaned_status == "reviewed" else None),
    )
    try:
        saved = _commit_screening_with_reference_retry(db, record)
    except IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Screening record could not be saved due to a data integrity conflict.",
        ) from exc
    return serialize_screening_record(saved, patient=patient, doctor_name=doctor.full_name)


@router.get("", response_model=list[ScreeningRecordResponse])
def list_screenings(
    patient_id: Optional[str] = Query(default=None, max_length=36),
    q: Optional[str] = Query(default=None, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[ScreeningRecordResponse]:
    """List screening records strictly scoped to the authenticated doctor's hospital."""
    stmt = (
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            Patient.hospital_id == doctor.hospital_id,
        )
    )
    if patient_id:
        stmt = stmt.where(ScreeningRecord.patient_id == patient_id)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(
                ScreeningRecord.reference_id.ilike(pattern),
                Patient.full_name.ilike(pattern),
                Patient.hospital_patient_id.ilike(pattern),
            )
        )
    stmt = stmt.order_by(ScreeningRecord.screened_at.desc()).limit(limit).offset(offset)
    pairs = db.execute(stmt).all()

    doctor_ids = {rec.doctor_id for rec, _ in pairs if rec.doctor_id}
    doctors_by_id: dict[str, str] = {}
    if doctor_ids:
        doc_rows = db.execute(
            select(Doctor.id, Doctor.full_name).where(Doctor.id.in_(doctor_ids))
        ).all()
        doctors_by_id = {did: name for did, name in doc_rows}

    return [
        serialize_screening_record(
            rec,
            patient=pat,
            doctor_name=doctors_by_id.get(rec.doctor_id or ""),
        )
        for rec, pat in pairs
    ]


@router.get("/{screening_id}", response_model=ScreeningRecordResponse)
def get_screening_record(
    screening_id: str,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> ScreeningRecordResponse:
    """Retrieve a single screening record strictly within the authenticated doctor's hospital."""
    row = db.execute(
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.id == screening_id,
            ScreeningRecord.hospital_id == doctor.hospital_id,
            Patient.hospital_id == doctor.hospital_id,
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Screening record not found.",
        )
    rec, patient = row
    doc = db.get(Doctor, rec.doctor_id) if rec.doctor_id else None
    return serialize_screening_record(
        rec,
        patient=patient,
        doctor_name=doc.full_name if doc else None,
    )


@router.patch("/{screening_id}", response_model=ScreeningRecordResponse)
def update_screening_record(
    screening_id: str,
    payload: ScreeningUpdateRequest,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> ScreeningRecordResponse:
    """Update clinician note, review state, or private storage references within the doctor's hospital."""
    row = db.execute(
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.id == screening_id,
            ScreeningRecord.hospital_id == doctor.hospital_id,
            Patient.hospital_id == doctor.hospital_id,
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Screening record not found.",
        )
    rec, patient = row

    requested_status = validate_status_value(payload.status) if payload.status is not None else None
    requested_reviewed = payload.clinician_reviewed

    # Reject contradictory clinician_reviewed + status combinations
    if requested_reviewed is False and requested_status == "reviewed":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Contradictory update: status cannot be 'reviewed' when clinician_reviewed is false.",
        )
    if requested_reviewed is True and requested_status == "completed":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Contradictory update: status cannot be 'completed' when clinician_reviewed is true.",
        )

    if payload.doctor_note is not None:
        rec.doctor_note = payload.doctor_note.strip()

    now = datetime.now(timezone.utc)
    if requested_reviewed is not None:
        rec.clinician_reviewed = requested_reviewed
        rec.clinician_reviewed_at = now if requested_reviewed else None
        if requested_status is not None:
            rec.status = requested_status
        elif requested_reviewed and rec.status == "completed":
            rec.status = "reviewed"
        elif not requested_reviewed and rec.status == "reviewed":
            rec.status = "completed"
    elif requested_status is not None:
        rec.status = requested_status
        if requested_status == "reviewed":
            rec.clinician_reviewed = True
            if rec.clinician_reviewed_at is None:
                rec.clinician_reviewed_at = now
        elif requested_status == "completed":
            rec.clinician_reviewed = False
            rec.clinician_reviewed_at = None

    if "gradcam_storage_ref" in payload.model_fields_set:
        rec.gradcam_storage_ref = validate_private_storage_ref(
            payload.gradcam_storage_ref,
            "gradcam_storage_ref",
            expected_hospital_id=doctor.hospital_id,
        )

    if "report_storage_ref" in payload.model_fields_set:
        rec.report_storage_ref = validate_private_storage_ref(
            payload.report_storage_ref,
            "report_storage_ref",
            expected_hospital_id=doctor.hospital_id,
        )

    rec.updated_at = now
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Screening record update failed due to a data integrity conflict.",
        ) from exc
    db.refresh(rec)

    doc = db.get(Doctor, rec.doctor_id) if rec.doctor_id else None
    return serialize_screening_record(
        rec,
        patient=patient,
        doctor_name=doc.full_name if doc else None,
    )
