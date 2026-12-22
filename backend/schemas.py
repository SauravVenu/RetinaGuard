"""Phase 7: Pydantic response schemas for the RetinaGuard FastAPI service."""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.auth import (
    normalize_and_validate_doctor_id,
    normalize_and_validate_hospital_code,
)

CANONICAL_DR_GRADE_LABELS: dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}
PROBABILITY_SUM_TOLERANCE = 1e-2


class HealthResponse(BaseModel):
    status: str
    model_architecture: str
    trained_checkpoint_loaded: bool
    device: str
    checkpoint_path: Optional[str] = None
    disclaimer: str


class ReadinessResponse(BaseModel):
    status: str
    database: str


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
    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=200)
    doctor_id: str = Field(..., min_length=3, max_length=61)
    hospital_code: str = Field(..., min_length=2, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("doctor_id")
    @classmethod
    def _validate_doctor_id(cls, value: str) -> str:
        return normalize_and_validate_doctor_id(value)

    @field_validator("hospital_code")
    @classmethod
    def _validate_hospital_code(cls, value: str) -> str:
        return normalize_and_validate_hospital_code(value)


class DoctorLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_id: str = Field(..., min_length=3, max_length=61)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("doctor_id")
    @classmethod
    def _validate_doctor_id(cls, value: str) -> str:
        return normalize_and_validate_doctor_id(value)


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
    model_config = ConfigDict(extra="forbid")

    hospital_patient_id: str = Field(..., min_length=1, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=200)
    age: Optional[int] = Field(default=None, ge=1, le=120)
    sex: Optional[str] = Field(default=None, max_length=32)


class PatientUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    model_config = ConfigDict(extra="forbid")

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
    original_filename: Optional[str] = Field(default=None, max_length=255)
    doctor_note: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def validate_prediction_consistency(self) -> "ScreeningCreateRequest":
        expected_label = CANONICAL_DR_GRADE_LABELS[self.predicted_grade]
        if self.predicted_label.strip() != expected_label:
            raise ValueError(
                f"predicted_label '{self.predicted_label}' does not match canonical label "
                f"'{expected_label}' for grade {self.predicted_grade}."
            )

        if not math.isfinite(self.confidence):
            raise ValueError("confidence must be a finite number between 0 and 1.")

        seen_grades: dict[int, float] = {}
        total_prob = 0.0
        for item in self.probabilities:
            if not math.isfinite(item.probability):
                raise ValueError("All class probabilities must be finite numbers.")
            if item.grade in seen_grades:
                raise ValueError(f"Duplicate grade {item.grade} in probabilities.")
            canonical = CANONICAL_DR_GRADE_LABELS[item.grade]
            if item.label.strip() != canonical:
                raise ValueError(
                    f"Probability label '{item.label}' does not match canonical label "
                    f"'{canonical}' for grade {item.grade}."
                )
            seen_grades[item.grade] = item.probability
            total_prob += item.probability

        if set(seen_grades.keys()) != {0, 1, 2, 3, 4}:
            raise ValueError("probabilities must contain distinct entries for grades 0, 1, 2, 3, and 4.")

        if abs(total_prob - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError(
                f"probabilities must sum to 1.0 within ±{PROBABILITY_SUM_TOLERANCE} (got {total_prob:.4f})."
            )

        predicted_prob = seen_grades[self.predicted_grade]
        if abs(self.confidence - predicted_prob) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError(
                f"confidence ({self.confidence:.4f}) must match the predicted grade probability "
                f"({predicted_prob:.4f}) within ±{PROBABILITY_SUM_TOLERANCE}."
            )
        return self


class ScreeningUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_note: Optional[str] = Field(default=None, max_length=4000)
    clinician_reviewed: Optional[bool] = None
    status: Optional[str] = Field(default=None, max_length=32)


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
    doctor_login_id: Optional[str] = None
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
    original_image_storage_ref: Optional[str] = None
    gradcam_storage_ref: Optional[str] = None
    report_storage_ref: Optional[str] = None
    original_filename: Optional[str] = None
    doctor_note: str
    clinician_reviewed: bool
    clinician_reviewed_at: Optional[str] = None
    reviewed_by_doctor_id: Optional[str] = None
    reviewed_by_doctor_name: Optional[str] = None
    reviewed_by_doctor_login_id: Optional[str] = None
    created_at: str
    updated_at: str


class SignedArtifactUrlResponse(BaseModel):
    artifact: str
    signed_url: str
    expires_in: int
    storage_ref: str
