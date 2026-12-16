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
