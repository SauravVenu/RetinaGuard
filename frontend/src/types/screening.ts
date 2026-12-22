export interface HealthResponse {
  status: string;
  model_architecture: string;
  trained_checkpoint_loaded: boolean;
  device: string;
  checkpoint_path: string | null;
  disclaimer: string;
}

export interface ClassProbability {
  grade: number;
  label: string;
  probability: number;
}

export interface UncertaintyReport {
  is_uncertain: boolean;
  low_confidence: boolean;
  high_entropy: boolean;
  entropy: number;
  max_entropy: number;
  reasons: string[];
}

export interface QualityWarning {
  code: string;
  severity: string;
  message: string;
  value: number;
  threshold: number;
}

export interface QualityReport {
  passed: boolean;
  allow_grading: boolean;
  warnings: QualityWarning[];
  metrics: Record<string, number>;
}

export interface ExplainabilityReport {
  method: string;
  target_class: number;
  preprocessed_image_data_uri: string;
  gradcam_overlay_data_uri: string | null;
  limitation_note: string;
}

export interface PredictionResponse {
  predicted_grade: number;
  predicted_label: string;
  interpretation: string;
  confidence: number;
  probabilities: ClassProbability[];
  uncertainty: UncertaintyReport;
  quality: QualityReport;
  explainability: ExplainabilityReport;
  model_info: Record<string, unknown>;
  disclaimer: string;
  screening_record_id?: string | null;
  screening_reference_id?: string | null;
}

export type AppSection = "home" | "dashboard" | "upload" | "results" | "report";

export type DashboardTab = "overview" | "history" | "reports" | "approvals";

export interface HospitalProfile {
  hospitalName: string;
  department: string;
  doctorName: string;
  hospitalIdOrEmail: string;
}

export interface PatientDetails {
  patientRecordId?: string | null;
  patientName: string;
  patientId: string;
  age: string;
  sex: string;
  eye: "" | "Right Eye (OD)" | "Left Eye (OS)" | "Both / Unspecified";
}

export interface BackendPatient {
  id: string;
  hospital_id: string;
  hospital_patient_id: string;
  full_name: string;
  age: number | null;
  sex: string | null;
  created_by_doctor_id: string | null;
  screening_count: number;
  created_at: string;
  updated_at: string;
}

export interface BackendScreeningRecord {
  id: string;
  reference_id: string;
  hospital_id: string;
  patient_id: string;
  patient_name: string;
  hospital_patient_id: string;
  patient_age: number | null;
  patient_sex: string | null;
  doctor_id: string | null;
  doctor_name: string | null;
  doctor_login_id?: string | null;
  eye: PatientDetails["eye"];
  screened_at: string;
  predicted_grade: number;
  predicted_label: string;
  confidence: number;
  probabilities: ClassProbability[];
  model_architecture: string;
  model_version: string | null;
  status: string;
  is_uncertain: boolean;
  uncertainty: UncertaintyReport | null;
  quality_passed: boolean;
  quality: QualityReport | null;
  original_image_storage_ref: string | null;
  gradcam_storage_ref: string | null;
  report_storage_ref: string | null;
  original_filename: string | null;
  doctor_note: string;
  clinician_reviewed: boolean;
  clinician_reviewed_at: string | null;
  reviewed_by_doctor_id?: string | null;
  reviewed_by_doctor_name?: string | null;
  reviewed_by_doctor_login_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface SignedArtifactUrlResponse {
  artifact: "original" | "gradcam" | "report";
  signed_url: string;
  expires_in: number;
  storage_ref: string;
}

export interface ScreeningRecord {
  screeningRecordId?: string | null;
  referenceId: string;
  timestampIso: string;
  patient: PatientDetails;
  fileName: string;
  fileSizeBytes: number;
  originalImageDataUrl: string;
  result: PredictionResponse;
  doctorNote: string;
  clinicianReviewed: boolean;
  clinicianReviewedAtIso: string | null;
  performedByDoctorName?: string | null;
  performedByDoctorId?: string | null;
  reviewedByDoctorName?: string | null;
  reviewedByDoctorId?: string | null;
  storageRefs?: {
    original?: string | null;
    gradcam?: string | null;
    report?: string | null;
  };
  artifactUrlExpiresAtMs?: {
    original?: number | null;
    gradcam?: number | null;
  };
}
