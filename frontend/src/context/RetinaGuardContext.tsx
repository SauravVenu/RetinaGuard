"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  createPatient,
  listPatients,
  listScreenings,
  updatePatient,
  updateScreening,
} from "@/services/api";
import {
  fetchAuthenticatedProfile,
  submitClinicalLogout,
  type AuthenticatedDoctor,
} from "@/services/auth";
import type {
  AppSection,
  BackendPatient,
  BackendScreeningRecord,
  DashboardTab,
  HospitalProfile,
  PatientDetails,
  PredictionResponse,
  ScreeningRecord,
} from "@/types/screening";

interface PatientSaveOutcome {
  ok: boolean;
  error?: string;
  patient?: BackendPatient;
}

interface RetinaGuardContextValue {
  isAuthenticated: boolean;
  authChecking: boolean;
  authenticatedDoctor: AuthenticatedDoctor | null;
  completeLogin: (doctor: AuthenticatedDoctor) => void;
  activeSection: AppSection;
  setActiveSection: (section: AppSection) => void;
  dashboardTab: DashboardTab;
  setDashboardTab: (tab: DashboardTab) => void;
  profile: HospitalProfile;
  updateProfile: (patch: Partial<HospitalProfile>) => void;
  draftPatient: PatientDetails;
  updateDraftPatient: (patch: Partial<PatientDetails>) => void;
  resetDraftPatient: () => void;
  patients: BackendPatient[];
  isLoadingClinicalData: boolean;
  clinicalDataError: string | null;
  refreshClinicalData: () => Promise<void>;
  saveOrSelectDraftPatient: () => Promise<PatientSaveOutcome>;
  sessionScreenings: ScreeningRecord[];
  currentScreening: ScreeningRecord | null;
  selectScreening: (referenceId: string, nextSection?: AppSection) => void;
  recordNewScreening: (input: {
    fileName: string;
    fileSizeBytes: number;
    originalImageDataUrl: string;
    result: PredictionResponse;
  }) => ScreeningRecord;
  updateCurrentDoctorNote: (note: string) => void;
  setCurrentClinicianReviewed: (reviewed: boolean) => void;
  signOut: () => Promise<void>;
}

const DEFAULT_PROFILE: HospitalProfile = {
  hospitalName: "RetinaGuard Clinical Center",
  department: "Ophthalmology",
  doctorName: "",
  hospitalIdOrEmail: "",
};

const EMPTY_PATIENT: PatientDetails = {
  patientRecordId: null,
  patientName: "",
  patientId: "",
  age: "",
  sex: "",
  eye: "Right Eye (OD)",
};

const RetinaGuardContext = createContext<RetinaGuardContextValue | null>(null);

function generateScreeningReference(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  const rand = Math.floor(1000 + Math.random() * 9000);
  return `RG-${y}${m}${d}-${rand}`;
}

function backendScreeningToUiRecord(
  rec: BackendScreeningRecord,
  existing?: ScreeningRecord
): ScreeningRecord {
  const fallbackResult: PredictionResponse = existing?.result ?? {
    predicted_grade: rec.predicted_grade,
    predicted_label: rec.predicted_label,
    interpretation: "",
    confidence: rec.confidence,
    probabilities: rec.probabilities,
    uncertainty: rec.uncertainty ?? {
      is_uncertain: rec.is_uncertain,
      low_confidence: rec.is_uncertain,
      high_entropy: false,
      entropy: 0,
      max_entropy: 1,
      reasons: [],
    },
    quality: rec.quality ?? {
      passed: rec.quality_passed,
      allow_grading: true,
      warnings: [],
      metrics: {},
    },
    explainability: {
      method: "Grad-CAM",
      target_class: rec.predicted_grade,
      preprocessed_image_data_uri: "",
      gradcam_overlay_data_uri: null,
      limitation_note: "Visual attention map is available during the active screening session.",
    },
    model_info: {
      architecture: rec.model_architecture,
      version: rec.model_version,
    },
    disclaimer:
      "Educational screening prototype — not a clinically validated diagnostic system.",
    screening_record_id: rec.id,
    screening_reference_id: rec.reference_id,
  };

  return {
    screeningRecordId: rec.id,
    referenceId: rec.reference_id,
    timestampIso: rec.screened_at,
    patient: {
      patientRecordId: rec.patient_id,
      patientName: rec.patient_name,
      patientId: rec.hospital_patient_id,
      age: rec.patient_age !== null ? String(rec.patient_age) : "",
      sex: rec.patient_sex ?? "",
      eye: rec.eye,
    },
    fileName: existing?.fileName ?? rec.original_filename ?? "fundus_image",
    fileSizeBytes: existing?.fileSizeBytes ?? 0,
    originalImageDataUrl: existing?.originalImageDataUrl ?? "",
    result: fallbackResult,
    doctorNote: rec.doctor_note,
    clinicianReviewed: rec.clinician_reviewed,
    clinicianReviewedAtIso: rec.clinician_reviewed_at,
  };
}

export function RetinaGuardProvider({ children }: { children: React.ReactNode }) {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [authChecking, setAuthChecking] = useState(true);
  const [authenticatedDoctor, setAuthenticatedDoctor] = useState<AuthenticatedDoctor | null>(null);
  const [activeSection, setActiveSectionState] = useState<AppSection>("home");
  const [dashboardTab, setDashboardTab] = useState<DashboardTab>("overview");
  const [profile, setProfile] = useState<HospitalProfile>(DEFAULT_PROFILE);
  const [draftPatient, setDraftPatient] = useState<PatientDetails>(EMPTY_PATIENT);
  const [patients, setPatients] = useState<BackendPatient[]>([]);
  const [isLoadingClinicalData, setIsLoadingClinicalData] = useState(false);
  const [clinicalDataError, setClinicalDataError] = useState<string | null>(null);
  const [sessionScreenings, setSessionScreenings] = useState<ScreeningRecord[]>([]);
  const [currentRefId, setCurrentRefId] = useState<string | null>(null);

  const applyDoctorProfile = useCallback((doctor: AuthenticatedDoctor) => {
    setAuthenticatedDoctor(doctor);
    setIsAuthenticated(true);
    setProfile((prev) => ({
      ...prev,
      hospitalName: doctor.hospital_name || prev.hospitalName,
      doctorName: doctor.full_name,
      hospitalIdOrEmail: doctor.hospital_login_id,
    }));
  }, []);

  const refreshClinicalData = useCallback(async () => {
    setIsLoadingClinicalData(true);
    setClinicalDataError(null);
    try {
      const [fetchedPatients, fetchedScreenings] = await Promise.all([
        listPatients(),
        listScreenings(),
      ]);
      setPatients(fetchedPatients);
      setSessionScreenings((prev) => {
        const byRef = new Map(prev.map((item) => [item.referenceId, item]));
        return fetchedScreenings.map((rec) =>
          backendScreeningToUiRecord(rec, byRef.get(rec.reference_id))
        );
      });
    } catch (err) {
      setClinicalDataError(
        err instanceof Error ? err.message : "Unable to load hospital records."
      );
    } finally {
      setIsLoadingClinicalData(false);
    }
  }, []);

  // Restore active HttpOnly cookie session on initial load if present
  useEffect(() => {
    let cancelled = false;
    fetchAuthenticatedProfile().then((doctor) => {
      if (cancelled) return;
      if (doctor && doctor.status === "active") {
        applyDoctorProfile(doctor);
      } else {
        setIsAuthenticated(false);
        setAuthenticatedDoctor(null);
        setActiveSectionState("home");
      }
      setAuthChecking(false);
    });
    return () => {
      cancelled = true;
    };
  }, [applyDoctorProfile]);

  // Hydrate hospital patients and screening history whenever authenticated
  useEffect(() => {
    if (!isAuthenticated) return;
    void refreshClinicalData();
  }, [isAuthenticated, refreshClinicalData]);

  const setActiveSection = useCallback(
    (section: AppSection) => {
      if (section !== "home" && !isAuthenticated) {
        setActiveSectionState("home");
        return;
      }
      setActiveSectionState(section);
    },
    [isAuthenticated]
  );

  const completeLogin = useCallback(
    (doctor: AuthenticatedDoctor) => {
      applyDoctorProfile(doctor);
      setDashboardTab("overview");
      setActiveSectionState("dashboard");
    },
    [applyDoctorProfile]
  );

  const updateProfile = useCallback((patch: Partial<HospitalProfile>) => {
    setProfile((prev) => ({ ...prev, ...patch }));
  }, []);

  const updateDraftPatient = useCallback((patch: Partial<PatientDetails>) => {
    setDraftPatient((prev) => ({ ...prev, ...patch }));
  }, []);

  const resetDraftPatient = useCallback(() => {
    setDraftPatient(EMPTY_PATIENT);
  }, []);

  const saveOrSelectDraftPatient = useCallback(async (): Promise<PatientSaveOutcome> => {
    const cleanedName = draftPatient.patientName.trim();
    const cleanedMrn = draftPatient.patientId.trim();
    const parsedAge = draftPatient.age.trim() ? Number(draftPatient.age.trim()) : null;
    const cleanedSex = draftPatient.sex.trim() || null;

    if (!cleanedName || cleanedName.length < 2) {
      return { ok: false, error: "Enter the patient name (at least 2 characters)." };
    }
    if (!cleanedMrn) {
      return { ok: false, error: "Enter the patient ID to start a screening." };
    }
    if (
      parsedAge !== null &&
      (!Number.isInteger(parsedAge) || parsedAge < 1 || parsedAge > 120)
    ) {
      return { ok: false, error: "Patient age must be a whole number between 1 and 120." };
    }

    try {
      const matches = await listPatients(cleanedMrn);
      const exactMatch = matches.find(
        (p) => p.hospital_patient_id.toLowerCase() === cleanedMrn.toLowerCase()
      );

      let saved: BackendPatient;
      if (exactMatch) {
        const needsUpdate =
          exactMatch.full_name !== cleanedName ||
          exactMatch.age !== parsedAge ||
          exactMatch.sex !== cleanedSex;
        saved = needsUpdate
          ? await updatePatient(exactMatch.id, {
              full_name: cleanedName,
              age: parsedAge,
              sex: cleanedSex,
            })
          : exactMatch;
      } else {
        saved = await createPatient({
          hospital_patient_id: cleanedMrn,
          full_name: cleanedName,
          age: parsedAge,
          sex: cleanedSex,
        });
      }

      setDraftPatient((prev) => ({
        ...prev,
        patientRecordId: saved.id,
        patientName: saved.full_name,
        patientId: saved.hospital_patient_id,
        age: saved.age !== null ? String(saved.age) : "",
        sex: saved.sex ?? "",
      }));
      setPatients((prev) => [saved, ...prev.filter((p) => p.id !== saved.id)]);
      return { ok: true, patient: saved };
    } catch (err) {
      return {
        ok: false,
        error:
          err instanceof Error
            ? err.message
            : "Unable to save patient record. Confirm the backend is running.",
      };
    }
  }, [draftPatient]);

  const recordNewScreening = useCallback(
    (input: {
      fileName: string;
      fileSizeBytes: number;
      originalImageDataUrl: string;
      result: PredictionResponse;
    }): ScreeningRecord => {
      const record: ScreeningRecord = {
        screeningRecordId: input.result.screening_record_id ?? null,
        referenceId:
          input.result.screening_reference_id || generateScreeningReference(),
        timestampIso: new Date().toISOString(),
        patient: { ...draftPatient },
        fileName: input.fileName,
        fileSizeBytes: input.fileSizeBytes,
        originalImageDataUrl: input.originalImageDataUrl,
        result: input.result,
        doctorNote: "",
        clinicianReviewed: false,
        clinicianReviewedAtIso: null,
      };
      setSessionScreenings((prev) => [
        record,
        ...prev.filter((item) => item.referenceId !== record.referenceId),
      ]);
      setCurrentRefId(record.referenceId);
      return record;
    },
    [draftPatient]
  );

  const selectScreening = useCallback(
    (referenceId: string, nextSection?: AppSection) => {
      setCurrentRefId(referenceId);
      if (nextSection) {
        setActiveSection(nextSection);
      }
    },
    [setActiveSection]
  );

  const updateCurrentDoctorNote = useCallback(
    (note: string) => {
      if (!currentRefId) return;
      let targetBackendId: string | null = null;
      setSessionScreenings((prev) =>
        prev.map((rec) => {
          if (rec.referenceId === currentRefId) {
            targetBackendId = rec.screeningRecordId ?? null;
            return { ...rec, doctorNote: note };
          }
          return rec;
        })
      );
      if (targetBackendId) {
        void updateScreening(targetBackendId, { doctor_note: note }).catch(() => {
          // Keep local edit intact if transient network error occurs
        });
      }
    },
    [currentRefId]
  );

  const setCurrentClinicianReviewed = useCallback(
    (reviewed: boolean) => {
      if (!currentRefId) return;
      let targetBackendId: string | null = null;
      setSessionScreenings((prev) =>
        prev.map((rec) => {
          if (rec.referenceId === currentRefId) {
            targetBackendId = rec.screeningRecordId ?? null;
            return {
              ...rec,
              clinicianReviewed: reviewed,
              clinicianReviewedAtIso: reviewed ? new Date().toISOString() : null,
            };
          }
          return rec;
        })
      );
      if (targetBackendId) {
        void updateScreening(targetBackendId, { clinician_reviewed: reviewed }).catch(() => {
          // Keep local state intact if transient network error occurs
        });
      }
    },
    [currentRefId]
  );

  const signOut = useCallback(async () => {
    await submitClinicalLogout();
    setIsAuthenticated(false);
    setAuthenticatedDoctor(null);
    setProfile(DEFAULT_PROFILE);
    setDraftPatient(EMPTY_PATIENT);
    setPatients([]);
    setSessionScreenings([]);
    setCurrentRefId(null);
    setClinicalDataError(null);
    setDashboardTab("overview");
    setActiveSectionState("home");
  }, []);

  const currentScreening =
    sessionScreenings.find((rec) => rec.referenceId === currentRefId) ??
    sessionScreenings[0] ??
    null;

  return (
    <RetinaGuardContext.Provider
      value={{
        isAuthenticated,
        authChecking,
        authenticatedDoctor,
        completeLogin,
        activeSection,
        setActiveSection,
        dashboardTab,
        setDashboardTab,
        profile,
        updateProfile,
        draftPatient,
        updateDraftPatient,
        resetDraftPatient,
        patients,
        isLoadingClinicalData,
        clinicalDataError,
        refreshClinicalData,
        saveOrSelectDraftPatient,
        sessionScreenings,
        currentScreening,
        selectScreening,
        recordNewScreening,
        updateCurrentDoctorNote,
        setCurrentClinicianReviewed,
        signOut,
      }}
    >
      {children}
    </RetinaGuardContext.Provider>
  );
}

export function useRetinaGuard(): RetinaGuardContextValue {
  const ctx = useContext(RetinaGuardContext);
  if (!ctx) {
    throw new Error("useRetinaGuard must be used inside RetinaGuardProvider");
  }
  return ctx;
}
