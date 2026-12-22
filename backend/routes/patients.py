"""Phase 9 Step B: Hospital-scoped patient management routes."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.auth import get_current_doctor
from backend.db import get_db
from backend.models import Doctor, Patient, ScreeningRecord, VALID_PATIENT_SEXES
from backend.schemas import (
    PatientCreateRequest,
    PatientResponse,
    PatientUpdateRequest,
    ScreeningRecordResponse,
)

router = APIRouter(prefix="/patients", tags=["patients"])

PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@ -]{0,127}$")


def _validate_patient_id_value(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned or not PATIENT_ID_PATTERN.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid hospital_patient_id format.",
        )
    return cleaned


def _validate_sex_value(raw: Optional[str]) -> Optional[str]:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned not in VALID_PATIENT_SEXES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid sex value. Allowed values: {', '.join(VALID_PATIENT_SEXES)}.",
        )
    return cleaned


def _to_patient_response(patient: Patient, *, screening_count: int = 0) -> PatientResponse:
    return PatientResponse(
        id=patient.id,
        hospital_id=patient.hospital_id,
        hospital_patient_id=patient.hospital_patient_id,
        full_name=patient.full_name,
        age=patient.age,
        sex=patient.sex,
        created_by_doctor_id=patient.created_by_doctor_id,
        screening_count=screening_count,
        created_at=patient.created_at.isoformat(),
        updated_at=patient.updated_at.isoformat(),
    )


def _get_hospital_patient_or_404(db: Session, *, patient_id: str, hospital_id: str) -> Patient:
    """Fetch a patient strictly scoped to the authenticated doctor's hospital (prevents IDOR)."""
    patient = db.execute(
        select(Patient).where(
            Patient.id == patient_id,
            Patient.hospital_id == hospital_id,
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found.",
        )
    return patient


@router.post("", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def register_patient(
    payload: PatientCreateRequest,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Register a patient strictly within the authenticated doctor's hospital."""
    cleaned_mrn = _validate_patient_id_value(payload.hospital_patient_id)
    cleaned_name = payload.full_name.strip()
    if len(cleaned_name) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Patient full_name must be at least 2 characters.",
        )
    cleaned_sex = _validate_sex_value(payload.sex)

    existing = db.execute(
        select(Patient).where(
            Patient.hospital_id == doctor.hospital_id,
            Patient.hospital_patient_id == cleaned_mrn,
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A patient with this Patient ID already exists in your hospital.",
        )

    patient = Patient(
        hospital_id=doctor.hospital_id,
        created_by_doctor_id=doctor.id,
        hospital_patient_id=cleaned_mrn,
        full_name=cleaned_name,
        age=payload.age,
        sex=cleaned_sex,
    )
    db.add(patient)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A patient with this Patient ID already exists in your hospital.",
        ) from exc
    db.refresh(patient)
    return _to_patient_response(patient, screening_count=0)


@router.get("/lookup", response_model=PatientResponse)
def lookup_patient_by_hospital_id(
    hospital_patient_id: str = Query(..., min_length=1, max_length=128),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Explicitly look up a single patient by exact Hospital Patient ID within the doctor's hospital."""
    cleaned_mrn = hospital_patient_id.strip()
    if not cleaned_mrn:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enter an exact Patient Hospital ID to retrieve a patient record.",
        )
    patient = db.execute(
        select(Patient).where(
            Patient.hospital_id == doctor.hospital_id,
            Patient.hospital_patient_id == cleaned_mrn,
        )
    ).scalar_one_or_none()
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found.",
        )
    count = db.execute(
        select(func.count(ScreeningRecord.id)).where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id == patient.id,
        )
    ).scalar_one()
    return _to_patient_response(patient, screening_count=int(count))


@router.get("", response_model=list[PatientResponse])
def list_patients(
    exact_mrn: Optional[str] = Query(default=None, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[PatientResponse]:
    """Look up a patient strictly by exact Hospital Patient ID within the authenticated doctor's hospital.

    Unscoped listing of all hospital patients is intentionally prohibited so logging in
    never exposes other patients' records automatically.
    """
    cleaned_mrn = (exact_mrn or "").strip()
    if not cleaned_mrn:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enter an exact Patient Hospital ID (exact_mrn) to look up a patient.",
        )
    stmt = (
        select(Patient)
        .where(
            Patient.hospital_id == doctor.hospital_id,
            Patient.hospital_patient_id == cleaned_mrn,
        )
        .order_by(Patient.updated_at.desc())
        .limit(limit)
        .offset(offset)
    )
    patients = db.execute(stmt).scalars().all()

    if not patients:
        return []

    patient_ids = [p.id for p in patients]
    count_rows = db.execute(
        select(ScreeningRecord.patient_id, func.count(ScreeningRecord.id))
        .where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id.in_(patient_ids),
        )
        .group_by(ScreeningRecord.patient_id)
    ).all()
    counts = {pid: int(cnt) for pid, cnt in count_rows}

    return [_to_patient_response(p, screening_count=counts.get(p.id, 0)) for p in patients]


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient(
    patient_id: str,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Retrieve a single patient by ID strictly within the authenticated doctor's hospital."""
    patient = _get_hospital_patient_or_404(
        db, patient_id=patient_id, hospital_id=doctor.hospital_id
    )
    count = db.execute(
        select(func.count(ScreeningRecord.id)).where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id == patient.id,
        )
    ).scalar_one()
    return _to_patient_response(patient, screening_count=int(count))


@router.patch("/{patient_id}", response_model=PatientResponse)
def update_patient(
    patient_id: str,
    payload: PatientUpdateRequest,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> PatientResponse:
    """Update patient details strictly within the authenticated doctor's hospital."""
    patient = _get_hospital_patient_or_404(
        db, patient_id=patient_id, hospital_id=doctor.hospital_id
    )

    if payload.hospital_patient_id is not None:
        cleaned_mrn = _validate_patient_id_value(payload.hospital_patient_id)
        if cleaned_mrn != patient.hospital_patient_id:
            dup = db.execute(
                select(Patient).where(
                    Patient.hospital_id == doctor.hospital_id,
                    Patient.hospital_patient_id == cleaned_mrn,
                    Patient.id != patient.id,
                )
            ).scalar_one_or_none()
            if dup is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Another patient with this Patient ID already exists in your hospital.",
                )
            patient.hospital_patient_id = cleaned_mrn

    if payload.full_name is not None:
        cleaned_name = payload.full_name.strip()
        if len(cleaned_name) < 2:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Patient full_name must be at least 2 characters.",
            )
        patient.full_name = cleaned_name

    if "age" in payload.model_fields_set:
        patient.age = payload.age

    if "sex" in payload.model_fields_set:
        patient.sex = _validate_sex_value(payload.sex)

    patient.updated_at = datetime.now(timezone.utc)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another patient with this Patient ID already exists in your hospital.",
        ) from exc
    db.refresh(patient)

    count = db.execute(
        select(func.count(ScreeningRecord.id)).where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id == patient.id,
        )
    ).scalar_one()
    return _to_patient_response(patient, screening_count=int(count))


@router.get("/{patient_id}/screenings", response_model=list[ScreeningRecordResponse])
def list_patient_screenings(
    patient_id: str,
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[ScreeningRecordResponse]:
    """List all screening records for a patient strictly within the authenticated doctor's hospital."""
    from backend.routes.screenings import serialize_screening_record

    patient = _get_hospital_patient_or_404(
        db, patient_id=patient_id, hospital_id=doctor.hospital_id
    )
    rows = db.execute(
        select(ScreeningRecord)
        .where(
            ScreeningRecord.hospital_id == doctor.hospital_id,
            ScreeningRecord.patient_id == patient.id,
        )
        .order_by(ScreeningRecord.screened_at.desc())
    ).scalars().all()

    doctor_ids = {
        did
        for r in rows
        for did in (r.doctor_id, r.reviewed_by_doctor_id)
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
            patient=patient,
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
        for rec in rows
    ]
