"""Phase 9 Step B: Hospital-scoped screening record persistence routes."""

from __future__ import annotations

from datetime import datetime, timezone
import posixpath
import re
from typing import Any, Optional
from urllib.parse import unquote
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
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
    SignedArtifactUrlResponse,
)
from backend.storage import (
    PrivateStorageBackend,
    StorageError,
    StorageObjectNotFoundError,
    StoragePathError,
    build_screening_object_path,
    get_signed_url_ttl_seconds,
    validate_screening_artifact_path,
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
    doctor_login_id: Optional[str] = None,
    reviewed_by_doctor_name: Optional[str] = None,
    reviewed_by_doctor_login_id: Optional[str] = None,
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
        doctor_login_id=doctor_login_id,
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
        original_image_storage_ref=rec.original_image_storage_ref,
        gradcam_storage_ref=rec.gradcam_storage_ref,
        report_storage_ref=rec.report_storage_ref,
        original_filename=rec.original_filename,
        doctor_note=rec.doctor_note,
        clinician_reviewed=rec.clinician_reviewed,
        clinician_reviewed_at=(
            rec.clinician_reviewed_at.isoformat() if rec.clinician_reviewed_at else None
        ),
        reviewed_by_doctor_id=rec.reviewed_by_doctor_id,
        reviewed_by_doctor_name=reviewed_by_doctor_name,
        reviewed_by_doctor_login_id=reviewed_by_doctor_login_id,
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
    screening_id: Optional[str] = None,
    original_image_storage_ref: Optional[str] = None,
    gradcam_storage_ref: Optional[str] = None,
) -> ScreeningRecord:
    """Persist a ScreeningRecord directly from a predictor output dict (no raw images stored)."""
    model_info = prediction_result.get("model_info") or {}
    uncertainty = prediction_result.get("uncertainty") or {}
    quality = prediction_result.get("quality") or {}

    record = ScreeningRecord(
        id=screening_id or str(uuid.uuid4()),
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
        original_image_storage_ref=original_image_storage_ref,
        gradcam_storage_ref=gradcam_storage_ref,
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
        original_image_storage_ref=None,
        gradcam_storage_ref=None,
        report_storage_ref=None,
        original_filename=payload.original_filename.strip() if payload.original_filename else None,
        doctor_note=payload.doctor_note.strip(),
        clinician_reviewed=(cleaned_status == "reviewed"),
        clinician_reviewed_at=(datetime.now(timezone.utc) if cleaned_status == "reviewed" else None),
        reviewed_by_doctor_id=(doctor.id if cleaned_status == "reviewed" else None),
    )
    try:
        saved = _commit_screening_with_reference_retry(db, record)
    except IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Screening record could not be saved due to a data integrity conflict.",
        ) from exc
    return serialize_screening_record(
        saved,
        patient=patient,
        doctor_name=doctor.full_name,
        doctor_login_id=doctor.hospital_login_id,
        reviewed_by_doctor_name=(doctor.full_name if cleaned_status == "reviewed" else None),
        reviewed_by_doctor_login_id=(
            doctor.hospital_login_id if cleaned_status == "reviewed" else None
        ),
    )


@router.get("", response_model=list[ScreeningRecordResponse])
def list_screenings(
    patient_id: Optional[str] = Query(default=None, max_length=36),
    q: Optional[str] = Query(default=None, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[ScreeningRecordResponse]:
    """List complete hospital-wide screening history for an explicitly selected patient.

    Unscoped hospital-wide screening dumps are prohibited; a doctor must explicitly
    select a patient (after exact Hospital Patient ID lookup) before viewing history.
    """
    cleaned_patient_id = (patient_id or "").strip()
    if not cleaned_patient_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Specify a patient_id to view screening history.",
        )

    patient = db.execute(
        select(Patient).where(
            Patient.id == cleaned_patient_id,
            Patient.hospital_id == doctor.hospital_id,
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found.",
        )

    stmt = (
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            Patient.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id == patient.id,
        )
    )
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

    doctor_ids = {
        did
        for rec, _ in pairs
        for did in (rec.doctor_id, rec.reviewed_by_doctor_id)
        if did
    }
    doctors_by_id: dict[str, tuple[str, str]] = {}
    if doctor_ids:
        doc_rows = db.execute(
            select(Doctor.id, Doctor.full_name, Doctor.hospital_login_id).where(
                Doctor.id.in_(doctor_ids)
            )
        ).all()
        doctors_by_id = {did: (name, login_id) for did, name, login_id in doc_rows}

    return [
        serialize_screening_record(
            rec,
            patient=pat,
            doctor_name=doctors_by_id[rec.doctor_id][0]
            if rec.doctor_id and rec.doctor_id in doctors_by_id
            else None,
            doctor_login_id=doctors_by_id[rec.doctor_id][1]
            if rec.doctor_id and rec.doctor_id in doctors_by_id
            else None,
            reviewed_by_doctor_name=doctors_by_id[rec.reviewed_by_doctor_id][0]
            if rec.reviewed_by_doctor_id and rec.reviewed_by_doctor_id in doctors_by_id
            else None,
            reviewed_by_doctor_login_id=doctors_by_id[rec.reviewed_by_doctor_id][1]
            if rec.reviewed_by_doctor_id and rec.reviewed_by_doctor_id in doctors_by_id
            else None,
        )
        for rec, pat in pairs
    ]


@router.get("/mine", response_model=list[ScreeningRecordResponse])
def list_my_screenings(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[ScreeningRecordResponse]:
    """List screenings performed strictly by the authenticated doctor within their hospital."""
    stmt = (
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            Patient.hospital_id == doctor.hospital_id,
            ScreeningRecord.doctor_id == doctor.id,
        )
        .order_by(ScreeningRecord.screened_at.desc())
        .limit(limit)
        .offset(offset)
    )
    pairs = db.execute(stmt).all()
    reviewer_ids = {rec.reviewed_by_doctor_id for rec, _ in pairs if rec.reviewed_by_doctor_id}
    reviewers_by_id: dict[str, tuple[str, str]] = {}
    if reviewer_ids:
        rev_rows = db.execute(
            select(Doctor.id, Doctor.full_name, Doctor.hospital_login_id).where(
                Doctor.id.in_(reviewer_ids)
            )
        ).all()
        reviewers_by_id = {did: (name, login_id) for did, name, login_id in rev_rows}

    return [
        serialize_screening_record(
            rec,
            patient=pat,
            doctor_name=doctor.full_name,
            doctor_login_id=doctor.hospital_login_id,
            reviewed_by_doctor_name=reviewers_by_id[rec.reviewed_by_doctor_id][0]
            if rec.reviewed_by_doctor_id and rec.reviewed_by_doctor_id in reviewers_by_id
            else None,
            reviewed_by_doctor_login_id=reviewers_by_id[rec.reviewed_by_doctor_id][1]
            if rec.reviewed_by_doctor_id and rec.reviewed_by_doctor_id in reviewers_by_id
            else None,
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
    reviewer = db.get(Doctor, rec.reviewed_by_doctor_id) if rec.reviewed_by_doctor_id else None
    return serialize_screening_record(
        rec,
        patient=patient,
        doctor_name=doc.full_name if doc else None,
        doctor_login_id=doc.hospital_login_id if doc else None,
        reviewed_by_doctor_name=reviewer.full_name if reviewer else None,
        reviewed_by_doctor_login_id=reviewer.hospital_login_id if reviewer else None,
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
        rec.reviewed_by_doctor_id = doctor.id if requested_reviewed else None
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
            rec.reviewed_by_doctor_id = doctor.id
        elif requested_status == "completed":
            rec.clinician_reviewed = False
            rec.clinician_reviewed_at = None
            rec.reviewed_by_doctor_id = None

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
    reviewer = db.get(Doctor, rec.reviewed_by_doctor_id) if rec.reviewed_by_doctor_id else None
    return serialize_screening_record(
        rec,
        patient=patient,
        doctor_name=doc.full_name if doc else None,
        doctor_login_id=doc.hospital_login_id if doc else None,
        reviewed_by_doctor_name=reviewer.full_name if reviewer else None,
        reviewed_by_doctor_login_id=reviewer.hospital_login_id if reviewer else None,
    )


MAX_PDF_UPLOAD_BYTES = 15 * 1024 * 1024
VALID_ARTIFACT_KINDS = frozenset({"original", "gradcam", "report"})


def _get_storage(request: Request) -> PrivateStorageBackend:
    storage = getattr(request.app.state, "storage", None)
    if storage is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Private storage service is not configured.",
        )
    return storage


def _get_hospital_screening_and_patient_or_404(
    db: Session,
    *,
    screening_id: str,
    hospital_id: str,
) -> tuple[ScreeningRecord, Patient]:
    row = db.execute(
        select(ScreeningRecord, Patient)
        .join(Patient, ScreeningRecord.patient_id == Patient.id)
        .where(
            ScreeningRecord.id == screening_id,
            ScreeningRecord.hospital_id == hospital_id,
            Patient.hospital_id == hospital_id,
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Screening record not found.",
        )
    return row


def _resolve_artifact_ref(rec: ScreeningRecord, artifact_kind: str, hospital_id: str) -> str:
    if artifact_kind not in VALID_ARTIFACT_KINDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid artifact type. Must be one of: original, gradcam, report.",
        )
    ref_map = {
        "original": rec.original_image_storage_ref,
        "gradcam": rec.gradcam_storage_ref,
        "report": rec.report_storage_ref,
    }
    ref = ref_map[artifact_kind]
    if not ref:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Requested {artifact_kind} artifact is not available for this screening.",
        )
    try:
        return validate_screening_artifact_path(
            ref,
            expected_hospital_id=hospital_id,
            expected_patient_id=rec.patient_id,
            expected_screening_id=rec.id,
            artifact_kind=artifact_kind,
        )
    except StoragePathError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Stored artifact reference failed screening ownership verification.",
        ) from exc


@router.post("/{screening_id}/report", response_model=ScreeningRecordResponse)
async def upload_screening_report_pdf(
    screening_id: str,
    request: Request,
    file: UploadFile = File(...),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> ScreeningRecordResponse:
    """Upload a generated clinical PDF report into an immutable versioned private object."""
    rec, patient = _get_hospital_screening_and_patient_or_404(
        db, screening_id=screening_id, hospital_id=doctor.hospital_id
    )
    strict_report_validation = bool(
        getattr(request.app.state, "require_patient_for_predict", False)
    )
    if rec.predicted_grade is None or not (0 <= int(rec.predicted_grade) <= 4):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Cannot store report: screening does not have a valid completed prediction.",
        )
    if strict_report_validation:
        original_ref = (rec.original_image_storage_ref or "").strip()
        if not original_ref:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Cannot store report: screening is missing a verified uploaded retinal image reference.",
            )
        try:
            verified_original_ref = validate_screening_artifact_path(
                original_ref,
                expected_hospital_id=doctor.hospital_id,
                expected_patient_id=patient.id,
                expected_screening_id=rec.id,
                artifact_kind="original",
            )
            storage_check = _get_storage(request)
            orig_bytes, _ = storage_check.download_bytes(verified_original_ref)
            if not orig_bytes:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Cannot store report: referenced original retinal image is empty.",
                )
        except HTTPException:
            raise
        except (StoragePathError, StorageError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Cannot store report: referenced original retinal image could not be verified in private storage.",
            ) from exc
        if (
            not (patient.full_name or "").strip()
            or not (patient.hospital_patient_id or "").strip()
            or patient.age is None
            or not (1 <= int(patient.age) <= 120)
            or not (patient.sex or "").strip()
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Cannot store report: patient record is missing mandatory details (name, hospital ID, age 1-120, sex).",
            )
        validate_eye_value(rec.eye)
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content-Type must be application/pdf for report uploads.",
        )
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF report is empty.",
        )
    if len(pdf_bytes) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded PDF report exceeds maximum allowed size (15 MB).",
        )
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid PDF document.",
        )

    storage = _get_storage(request)
    previous_report_ref = rec.report_storage_ref
    new_report_ref = build_screening_object_path(
        hospital_id=doctor.hospital_id,
        patient_id=patient.id,
        screening_id=rec.id,
        artifact_kind="report",
        version_id=uuid.uuid4().hex,
    )
    try:
        storage.upload_bytes(new_report_ref, pdf_bytes, "application/pdf")
    except StorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store PDF report.",
        ) from exc

    rec.report_storage_ref = new_report_ref
    rec.updated_at = datetime.now(timezone.utc)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        # Only delete the newly uploaded version; previous_report_ref stays intact
        storage.cleanup_uploaded_objects([new_report_ref])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update screening record with stored report.",
        ) from exc

    # Best-effort cleanup of superseded report version after commit succeeds
    if previous_report_ref and previous_report_ref != new_report_ref:
        storage.cleanup_uploaded_objects([previous_report_ref])

    db.refresh(rec)
    doc = db.get(Doctor, rec.doctor_id) if rec.doctor_id else None
    reviewer = db.get(Doctor, rec.reviewed_by_doctor_id) if rec.reviewed_by_doctor_id else None
    return serialize_screening_record(
        rec,
        patient=patient,
        doctor_name=doc.full_name if doc else None,
        doctor_login_id=doc.hospital_login_id if doc else None,
        reviewed_by_doctor_name=reviewer.full_name if reviewer else None,
        reviewed_by_doctor_login_id=reviewer.hospital_login_id if reviewer else None,
    )


@router.get("/{screening_id}/artifacts/{artifact_kind}", response_model=SignedArtifactUrlResponse)
def get_screening_artifact_signed_url(
    screening_id: str,
    artifact_kind: str,
    request: Request,
    expires_in: Optional[int] = Query(default=None, ge=30, le=900),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> SignedArtifactUrlResponse:
    """Issue a short-lived signed URL for a private screening artifact after hospital verification."""
    rec, _ = _get_hospital_screening_and_patient_or_404(
        db, screening_id=screening_id, hospital_id=doctor.hospital_id
    )
    object_path = _resolve_artifact_ref(rec, artifact_kind, doctor.hospital_id)
    storage = _get_storage(request)
    ttl = get_signed_url_ttl_seconds(expires_in)

    try:
        signed_url, actual_ttl = storage.create_signed_url(
            object_path,
            expires_in_seconds=ttl,
            base_url=str(request.base_url).rstrip("/"),
        )
    except StorageObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored artifact object was not found.",
        ) from exc
    except StorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate signed artifact URL.",
        ) from exc

    return SignedArtifactUrlResponse(
        artifact=artifact_kind,
        signed_url=signed_url,
        expires_in=actual_ttl,
        storage_ref=object_path,
    )


@router.get("/{screening_id}/artifacts/{artifact_kind}/content")
def download_screening_artifact_content(
    screening_id: str,
    artifact_kind: str,
    request: Request,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> Response:
    """Stream private screening artifact bytes directly after verifying hospital ownership."""
    rec, _ = _get_hospital_screening_and_patient_or_404(
        db, screening_id=screening_id, hospital_id=doctor.hospital_id
    )
    object_path = _resolve_artifact_ref(rec, artifact_kind, doctor.hospital_id)
    storage = _get_storage(request)

    try:
        data, content_type = storage.download_bytes(object_path)
    except StorageObjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored artifact object was not found.",
        ) from exc
    except StorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve stored artifact.",
        ) from exc

    return Response(
        content=data,
        media_type=content_type,
        headers={"Cache-Control": "private, no-store"},
    )
