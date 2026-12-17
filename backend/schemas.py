"""Phase 7: Pydantic response schemas for the RetinaGuard FastAPI service."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_architecture: str
    trained_checkpoint_loaded: bool
    device: str
    checkpoint_path: Optional[str] = None
    disclaimer: str


class ClassProbability(BaseModel):
    grade: int = Field(..., ge=0, le=4)
    label: str
    probability: float = Field(..., ge=0.0, le=1.0)


class UncertaintyReport(BaseModel):
    is_uncertain: bool
    low_confidence: bool
    high_entropy: bool
    entropy: float
    max_entropy: float
    reasons: list[str]


class QualityWarningSchema(BaseModel):
    code: str
    severity: str
    message: str
    value: float
    threshold: float


class QualityReportSchema(BaseModel):
    passed: bool
    allow_grading: bool
    warnings: list[QualityWarningSchema]
    metrics: dict[str, float]


class ExplainabilitySchema(BaseModel):
    method: str
    target_class: int = Field(..., ge=0, le=4)
    preprocessed_image_data_uri: str
    gradcam_overlay_data_uri: Optional[str] = None
    limitation_note: str


class PredictionResponse(BaseModel):
    predicted_grade: int = Field(..., ge=0, le=4)
    predicted_label: str
    interpretation: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: list[ClassProbability]
    uncertainty: UncertaintyReport
    quality: QualityReportSchema
    explainability: ExplainabilitySchema
    model_info: dict[str, Any]
    disclaimer: str
    screening_record_id: Optional[str] = None
    screening_reference_id: Optional[str] = None


# Phase 9: Doctor authentication and hospital-admin approval schemas


class DoctorRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=200)
    hospital_id: str = Field(..., min_length=3, max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    email: Optional[str] = Field(default=None, max_length=255)
    hospital_code: Optional[str] = Field(default=None, max_length=64)


class DoctorLoginRequest(BaseModel):
    hospital_id: str = Field(..., min_length=2, max_length=128)
    password: str = Field(..., min_length=1, max_length=128)
    hospital_code: Optional[str] = Field(default=None, max_length=64)


class DoctorProfileResponse(BaseModel):
    id: str
    full_name: str
    hospital_login_id: str
    email: Optional[str] = None
    hospital_id: str
    hospital_code: str
    hospital_name: str
    role: str
    status: str
    created_at: str


class RegisterResponse(BaseModel):
    message: str
    doctor: DoctorProfileResponse


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    doctor: DoctorProfileResponse


class LogoutResponse(BaseModel):
    message: str


class DoctorStatusActionResponse(BaseModel):
    message: str
    doctor: DoctorProfileResponse



# Phase 9 Step B: Patient management and screening record schemas


class PatientCreateRequest(BaseModel):
    hospital_patient_id: str = Field(..., min_length=1, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=200)
    age: Optional[int] = Field(default=None, ge=1, le=120)
    sex: Optional[str] = Field(default=None, max_length=32)


class PatientUpdateRequest(BaseModel):
    hospital_patient_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=200)
    age: Optional[int] = Field(default=None, ge=1, le=120)
    sex: Optional[str] = Field(default=None, max_length=32)


class PatientResponse(BaseModel):
    id: str
    hospital_id: str
    hospital_patient_id: str
    full_name: str
    age: Optional[int] = None
    sex: Optional[str] = None
    created_by_doctor_id: Optional[str] = None
    screening_count: int = 0
    created_at: str
    updated_at: str


class ScreeningCreateRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=36)
    eye: str = Field(default="Right Eye (OD)", max_length=32)
    predicted_grade: int = Field(..., ge=0, le=4)
    predicted_label: str = Field(..., min_length=1, max_length=64)
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: list[ClassProbability] = Field(..., min_length=5, max_length=5)
    model_architecture: str = Field(..., min_length=1, max_length=64)
    model_version: Optional[str] = Field(default=None, max_length=128)
    status: str = Field(default="completed", max_length=32)
    is_uncertain: bool = False
    uncertainty: Optional[dict[str, Any]] = None
    quality_passed: bool = True
    quality: Optional[dict[str, Any]] = None
    gradcam_storage_ref: Optional[str] = Field(default=None, max_length=512)
    report_storage_ref: Optional[str] = Field(default=None, max_length=512)
    original_filename: Optional[str] = Field(default=None, max_length=255)
    doctor_note: str = Field(default="", max_length=4000)


class ScreeningUpdateRequest(BaseModel):
    doctor_note: Optional[str] = Field(default=None, max_length=4000)
    clinician_reviewed: Optional[bool] = None
    status: Optional[str] = Field(default=None, max_length=32)
    gradcam_storage_ref: Optional[str] = Field(default=None, max_length=512)
    report_storage_ref: Optional[str] = Field(default=None, max_length=512)


class ScreeningRecordResponse(BaseModel):
    id: str
    reference_id: str
    hospital_id: str
    patient_id: str
    patient_name: str
    hospital_patient_id: str
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = None
    doctor_id: Optional[str] = None
    doctor_name: Optional[str] = None
    eye: str
    screened_at: str
    predicted_grade: int
    predicted_label: str
    confidence: float
    probabilities: list[ClassProbability]
    model_architecture: str
    model_version: Optional[str] = None
    status: str
    is_uncertain: bool
    uncertainty: Optional[dict[str, Any]] = None
    quality_passed: bool
    quality: Optional[dict[str, Any]] = None
    gradcam_storage_ref: Optional[str] = None
    report_storage_ref: Optional[str] = None
    original_filename: Optional[str] = None
    doctor_note: str
    clinician_reviewed: bool
    clinician_reviewed_at: Optional[str] = None
    created_at: str
    updated_at: str
