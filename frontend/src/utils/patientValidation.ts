/**
 * Mandatory patient validation rules for RetinaGuard Phase 12.
 *
 * Enforces that all five required clinical patient fields (Name, Hospital ID,
 * Age 1-120, Sex, and Eye) are explicitly provided and valid, and that a
 * persisted `patientRecordId` exists before image upload or PDF generation.
 */

export interface PatientValidationInput {
  patientRecordId?: string | null;
  patientName?: string | null;
  patientId?: string | null;
  age?: string | number | null;
  sex?: string | null;
  eye?: string | null;
}

export interface PatientValidationResult {
  valid: boolean;
  error?: string;
}

const VALID_EYE_VALUES = new Set([
  "Right Eye (OD)",
  "Left Eye (OS)",
  "Both Eyes (OU)",
  "Right",
  "Left",
  "Both",
  "Both/Unspecified",
  "Unspecified",
]);

export function validatePatientDetails(
  patient: PatientValidationInput | null | undefined
): PatientValidationResult {
  if (!patient) {
    return { valid: false, error: "Enter all required patient details on the Dashboard first." };
  }
  if (!String(patient.patientName ?? "").trim()) {
    return { valid: false, error: "Patient Name is required." };
  }
  if (!String(patient.patientId ?? "").trim()) {
    return { valid: false, error: "Patient Hospital ID is required." };
  }
  const ageRaw = String(patient.age ?? "").trim();
  if (!ageRaw || !/^\d+$/.test(ageRaw)) {
    return { valid: false, error: "Age must be a valid integer between 1 and 120." };
  }
  const ageNum = Number(ageRaw);
  if (!Number.isInteger(ageNum) || ageNum < 1 || ageNum > 120) {
    return { valid: false, error: "Age must be an integer between 1 and 120." };
  }
  const sexClean = String(patient.sex ?? "").trim();
  if (!sexClean) {
    return { valid: false, error: "Sex must be explicitly selected." };
  }
  const eyeClean = String(patient.eye ?? "").trim();
  if (!eyeClean || !VALID_EYE_VALUES.has(eyeClean)) {
    return { valid: false, error: "Eye must be explicitly selected." };
  }
  return { valid: true };
}

export function hasValidPersistedPatient(
  patient: PatientValidationInput | null | undefined
): boolean {
  if (!patient || !String(patient.patientRecordId ?? "").trim()) {
    return false;
  }
  return validatePatientDetails(patient).valid;
}
