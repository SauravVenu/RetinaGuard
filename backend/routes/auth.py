"""Phase 9: Hospital-scoped doctor authentication and admin approval routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth import (
    clear_auth_cookie,
    create_access_token,
    decode_access_token,
    enforce_cookie_csrf,
    extract_token_and_source,
    get_current_doctor,
    get_jwt_expire_minutes,
    get_jwt_secret,
    hash_password,
    require_hospital_admin,
    revoke_token_payload,
    set_auth_cookie,
    verify_password,
)
from backend.db import get_db
from backend.models import Doctor, Hospital, VALID_DOCTOR_STATUSES
from backend.schemas import (
    DoctorLoginRequest,
    DoctorProfileResponse,
    DoctorRegisterRequest,
    DoctorStatusActionResponse,
    LoginResponse,
    LogoutResponse,
    RegisterResponse,
)

router = APIRouter(prefix="/auth", tags=["authentication"])

GENERIC_LOGIN_ERROR = "Invalid Hospital ID or password."


def _to_doctor_profile(doctor: Doctor, hospital: Hospital) -> DoctorProfileResponse:
    return DoctorProfileResponse(
        id=doctor.id,
        full_name=doctor.full_name,
        hospital_login_id=doctor.hospital_login_id,
        email=doctor.email,
        hospital_id=hospital.id,
        hospital_code=hospital.code,
        hospital_name=hospital.name,
        role=doctor.role,
        status=doctor.status,
        created_at=doctor.created_at.isoformat(),
    )


def _resolve_hospital_for_code(db: Session, hospital_code: str | None) -> Hospital:
    code = (
        (hospital_code or "").strip()
        or os.environ.get("RETINAGUARD_DEFAULT_HOSPITAL_CODE", "RG-CLINIC").strip()
        or "RG-CLINIC"
    )
    hospital = db.execute(select(Hospital).where(Hospital.code == code)).scalar_one_or_none()
    if hospital is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Specified hospital code is not registered.",
        )
    return hospital


@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
def register_doctor(
    payload: DoctorRegisterRequest,
    db: Session = Depends(get_db),
) -> RegisterResponse:
    """Register a new doctor account in ``pending`` status awaiting hospital-admin approval."""
    hospital = _resolve_hospital_for_code(db, payload.hospital_code)
    login_id = payload.hospital_id.strip()
    full_name = payload.full_name.strip()
    email = payload.email.strip().lower() if payload.email and payload.email.strip() else None

    existing = db.execute(
        select(Doctor).where(
            Doctor.hospital_id == hospital.id,
            Doctor.hospital_login_id == login_id,
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this Hospital ID is already registered.",
        )

    doctor = Doctor(
        hospital_id=hospital.id,
        hospital_login_id=login_id,
        full_name=full_name,
        email=email,
        password_hash=hash_password(payload.password),
        role="doctor",
        status="pending",
    )
    db.add(doctor)
    db.commit()
    db.refresh(doctor)

    return RegisterResponse(
        message="Registration submitted. A hospital administrator must approve your account before you can sign in.",
        doctor=_to_doctor_profile(doctor, hospital),
    )


@router.post("/login", response_model=LoginResponse)
def login_doctor(
    payload: DoctorLoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> LoginResponse:
    """Authenticate an active doctor by Hospital ID and password and issue a signed JWT."""
    login_id = payload.hospital_id.strip()

    if payload.hospital_code and payload.hospital_code.strip():
        hospital = db.execute(
            select(Hospital).where(Hospital.code == payload.hospital_code.strip())
        ).scalar_one_or_none()
        if hospital is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=GENERIC_LOGIN_ERROR,
            )
        doctor = db.execute(
            select(Doctor).where(
                Doctor.hospital_id == hospital.id,
                Doctor.hospital_login_id == login_id,
            )
        ).scalar_one_or_none()
    else:
        matches = db.execute(
            select(Doctor).where(Doctor.hospital_login_id == login_id)
        ).scalars().all()
        if len(matches) != 1:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=GENERIC_LOGIN_ERROR,
            )
        doctor = matches[0]
        hospital = db.get(Hospital, doctor.hospital_id)

    if doctor is None or hospital is None or not verify_password(payload.password, doctor.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=GENERIC_LOGIN_ERROR,
        )

    if doctor.status == "pending":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account is pending hospital administrator approval.",
        )
    if doctor.status == "rejected":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account application was not approved. Contact your hospital administrator.",
        )
    if doctor.status == "disabled":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account has been disabled. Contact your hospital administrator.",
        )

    expire_minutes = get_jwt_expire_minutes()
    token, _ = create_access_token(
        doctor=doctor,
        secret=get_jwt_secret(request),
        expires_delta=timedelta(minutes=expire_minutes),
    )
    cookie_secure = getattr(request.app.state, "cookie_secure", None)
    cookie_samesite = getattr(request.app.state, "cookie_samesite", None)
    set_auth_cookie(
        response,
        token,
        max_age_seconds=expire_minutes * 60,
        secure=cookie_secure,
        samesite=cookie_samesite,
    )

    return LoginResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expire_minutes * 60,
        doctor=_to_doctor_profile(doctor, hospital),
    )


@router.post("/logout", response_model=LogoutResponse)
def logout_doctor(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> LogoutResponse:
    """Revoke the active JWT on the server and clear the HttpOnly session cookie."""
    token, source = extract_token_and_source(request)
    if token:
        enforce_cookie_csrf(request, source)
        try:
            payload = decode_access_token(token, secret=get_jwt_secret(request))
            revoke_token_payload(db, payload)
        except HTTPException:
            # Expired or already invalid token — still clear cookie cleanly
            pass
    cookie_secure = getattr(request.app.state, "cookie_secure", None)
    cookie_samesite = getattr(request.app.state, "cookie_samesite", None)
    clear_auth_cookie(response, secure=cookie_secure, samesite=cookie_samesite)
    return LogoutResponse(message="Signed out successfully.")


@router.get("/me", response_model=DoctorProfileResponse)
def get_authenticated_profile(
    doctor: Doctor = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> DoctorProfileResponse:
    """Return the authenticated active doctor profile and hospital association."""
    hospital = db.get(Hospital, doctor.hospital_id)
    if hospital is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated hospital not found.",
        )
    return _to_doctor_profile(doctor, hospital)


@router.get("/admin/doctors", response_model=list[DoctorProfileResponse])
def list_hospital_doctors(
    status_filter: Optional[str] = Query(default=None, alias="status", max_length=32),
    admin: Doctor = Depends(require_hospital_admin),
    db: Session = Depends(get_db),
) -> list[DoctorProfileResponse]:
    """List doctor accounts strictly scoped to the authenticated admin's hospital."""
    hospital = db.get(Hospital, admin.hospital_id)
    assert hospital is not None
    stmt = select(Doctor).where(Doctor.hospital_id == admin.hospital_id)
    if status_filter and status_filter.strip():
        cleaned_status = status_filter.strip().lower()
        if cleaned_status not in VALID_DOCTOR_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid status filter. Allowed values: {', '.join(VALID_DOCTOR_STATUSES)}.",
            )
        stmt = stmt.where(Doctor.status == cleaned_status)
    doctors = db.execute(stmt.order_by(Doctor.created_at.desc())).scalars().all()
    return [_to_doctor_profile(doc, hospital) for doc in doctors]


@router.post(
    "/admin/doctors/{doctor_id}/approve",
    response_model=DoctorStatusActionResponse,
)
def approve_doctor_account(
    doctor_id: str,
    admin: Doctor = Depends(require_hospital_admin),
    db: Session = Depends(get_db),
) -> DoctorStatusActionResponse:
    """Approve a pending doctor account strictly within the admin's own hospital."""
    if doctor_id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot approve their own account.",
        )

    target = db.execute(
        select(Doctor).where(
            Doctor.id == doctor_id,
            Doctor.hospital_id == admin.hospital_id,
        )
    ).scalar_one_or_none()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor account not found in your hospital.",
        )
    if target.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot approve doctor account from status '{target.status}'. Only pending accounts can be approved.",
        )

    target.status = "active"
    target.approved_by_doctor_id = admin.id
    target.approved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(target)

    hospital = db.get(Hospital, admin.hospital_id)
    assert hospital is not None
    return DoctorStatusActionResponse(
        message="Doctor account approved.",
        doctor=_to_doctor_profile(target, hospital),
    )


@router.post(
    "/admin/doctors/{doctor_id}/reject",
    response_model=DoctorStatusActionResponse,
)
def reject_doctor_account(
    doctor_id: str,
    admin: Doctor = Depends(require_hospital_admin),
    db: Session = Depends(get_db),
) -> DoctorStatusActionResponse:
    """Reject a pending doctor account strictly within the admin's own hospital."""
    if doctor_id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot reject their own account.",
        )

    target = db.execute(
        select(Doctor).where(
            Doctor.id == doctor_id,
            Doctor.hospital_id == admin.hospital_id,
        )
    ).scalar_one_or_none()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor account not found in your hospital.",
        )
    if target.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot reject doctor account from status '{target.status}'. Only pending accounts can be rejected.",
        )

    target.status = "rejected"
    target.approved_by_doctor_id = admin.id
    target.approved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(target)

    hospital = db.get(Hospital, admin.hospital_id)
    assert hospital is not None
    return DoctorStatusActionResponse(
        message="Doctor account rejected.",
        doctor=_to_doctor_profile(target, hospital),
    )


@router.post(
    "/admin/doctors/{doctor_id}/disable",
    response_model=DoctorStatusActionResponse,
)
def disable_doctor_account(
    doctor_id: str,
    admin: Doctor = Depends(require_hospital_admin),
    db: Session = Depends(get_db),
) -> DoctorStatusActionResponse:
    """Disable an active doctor account strictly within the admin's own hospital."""
    if doctor_id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot disable their own account.",
        )

    target = db.execute(
        select(Doctor).where(
            Doctor.id == doctor_id,
            Doctor.hospital_id == admin.hospital_id,
        )
    ).scalar_one_or_none()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor account not found in your hospital.",
        )
    if target.status != "active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot disable doctor account from status '{target.status}'. Only active accounts can be disabled.",
        )

    target.status = "disabled"
    db.commit()
    db.refresh(target)

    hospital = db.get(Hospital, admin.hospital_id)
    assert hospital is not None
    return DoctorStatusActionResponse(
        message="Doctor account disabled.",
        doctor=_to_doctor_profile(target, hospital),
    )
