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
}

export type AppSection = "home" | "dashboard" | "upload" | "results" | "report";

export type DashboardTab = "overview" | "history" | "reports";

export interface HospitalProfile {
  hospitalName: string;
  department: string;
  doctorName: string;
  hospitalIdOrEmail: string;
}

export interface PatientDetails {
  patientName: string;
  patientId: string;
  age: string;
  sex: string;
  eye: "Right Eye (OD)" | "Left Eye (OS)" | "Both / Unspecified";
}

export interface ScreeningRecord {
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
}
