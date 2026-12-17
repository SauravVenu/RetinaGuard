"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  createPatient,
  fetchScreeningArtifactSignedUrl,
  findPatientByExactMrn,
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

export interface PatientSaveOutcome {
  ok: boolean;
  error?: string;
  patient?: BackendPatient;
  requiresConfirmation?: boolean;
  existingPatient?: BackendPatient;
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
  saveOrSelectDraftPatient: (options?: {
    overwriteExisting?: boolean;
  }) => Promise<PatientSaveOutcome>;
  selectExistingPatientForScreening: (patient: BackendPatient) => void;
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
  isSavingScreeningUpdate: boolean;
  screeningSaveError: string | null;
  clearScreeningSaveError: () => void;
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

const NOTE_SAVE_DEBOUNCE_MS = 600;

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
    storageRefs: {
      original: rec.original_image_storage_ref,
      gradcam: rec.gradcam_storage_ref,
      report: rec.report_storage_ref,
    },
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
  const [isSavingScreeningUpdate, setIsSavingScreeningUpdate] = useState(false);
  const [screeningSaveError, setScreeningSaveError] = useState<string | null>(null);

  const screeningsRef = useRef<ScreeningRecord[]>(sessionScreenings);
  screeningsRef.current = sessionScreenings;

  const noteDebounceTimerRef = useRef<number | null>(null);
  const noteSaveSeqRef = useRef<Record<string, number>>({});
  const reviewSaveSeqRef = useRef<Record<string, number>>({});

  useEffect(() => {
    return () => {
      if (noteDebounceTimerRef.current !== null) {
        window.clearTimeout(noteDebounceTimerRef.current);
      }
    };
  }, []);

  const clearScreeningSaveError = useCallback(() => {
    setScreeningSaveError(null);
  }, []);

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

  const selectExistingPatientForScreening = useCallback((patient: BackendPatient) => {
    setDraftPatient((prev) => ({
      ...prev,
      patientRecordId: patient.id,
      patientName: patient.full_name,
      patientId: patient.hospital_patient_id,
      age: patient.age !== null ? String(patient.age) : "",
      sex: patient.sex ?? "",
    }));
    setPatients((prev) => [patient, ...prev.filter((p) => p.id !== patient.id)]);
  }, []);

  const saveOrSelectDraftPatient = useCallback(
    async (options?: { overwriteExisting?: boolean }): Promise<PatientSaveOutcome> => {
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
        const exactMatch = await findPatientByExactMrn(cleanedMrn);

        let saved: BackendPatient;
        if (exactMatch) {
          const detailsDiffer =
            exactMatch.full_name !== cleanedName ||
            exactMatch.age !== parsedAge ||
            exactMatch.sex !== cleanedSex;

          if (detailsDiffer && !options?.overwriteExisting) {
            return {
              ok: false,
              requiresConfirmation: true,
              existingPatient: exactMatch,
              error: `Patient ID "${exactMatch.hospital_patient_id}" already belongs to ${exactMatch.full_name}. Choose whether to use the existing record or update it.`,
            };
          }

          saved = detailsDiffer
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

        selectExistingPatientForScreening(saved);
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
    },
    [draftPatient, selectExistingPatientForScreening]
  );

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
      setScreeningSaveError(null);
      return record;
    },
    [draftPatient]
  );

  const selectScreening = useCallback(
    (referenceId: string, nextSection?: AppSection) => {
      setCurrentRefId(referenceId);
      setScreeningSaveError(null);
      if (nextSection) {
        setActiveSection(nextSection);
      }

      const target = screeningsRef.current.find((rec) => rec.referenceId === referenceId);
      const backendId = target?.screeningRecordId;
      if (!target || !backendId) return;

      const needsOriginal = !target.originalImageDataUrl && Boolean(target.storageRefs?.original);
      const needsGradcam =
        !target.result.explainability.gradcam_overlay_data_uri &&
        Boolean(target.storageRefs?.gradcam);

      if (needsOriginal) {
        void fetchScreeningArtifactSignedUrl(backendId, "original")
          .then((signed) => {
            setSessionScreenings((prev) =>
              prev.map((rec) =>
                rec.referenceId === referenceId
                  ? { ...rec, originalImageDataUrl: signed.signed_url }
                  : rec
              )
            );
          })
          .catch(() => {
            // Leave placeholder if artifact is unavailable
          });
      }

      if (needsGradcam) {
        void fetchScreeningArtifactSignedUrl(backendId, "gradcam")
          .then((signed) => {
            setSessionScreenings((prev) =>
              prev.map((rec) =>
                rec.referenceId === referenceId
                  ? {
                      ...rec,
                      result: {
                        ...rec.result,
                        explainability: {
                          ...rec.result.explainability,
                          gradcam_overlay_data_uri: signed.signed_url,
                        },
                      },
                    }
                  : rec
              )
            );
          })
          .catch(() => {
            // Leave Grad-CAM unavailable if artifact is missing
          });
      }
    },
    [setActiveSection]
  );

  const updateCurrentDoctorNote = useCallback(
    (note: string) => {
      const targetRec =
        screeningsRef.current.find((rec) => rec.referenceId === currentRefId) ??
        screeningsRef.current[0] ??
        null;
      if (!targetRec) return;

      const targetRef = targetRec.referenceId;
      const targetBackendId = targetRec.screeningRecordId ?? null;
      const previousNote = targetRec.doctorNote;

      setScreeningSaveError(null);
      setSessionScreenings((prev) =>
        prev.map((rec) =>
          rec.referenceId === targetRef ? { ...rec, doctorNote: note } : rec
        )
      );

      if (!targetBackendId) return;

      if (noteDebounceTimerRef.current !== null) {
        window.clearTimeout(noteDebounceTimerRef.current);
      }
      const nextSeq = (noteSaveSeqRef.current[targetBackendId] ?? 0) + 1;
      noteSaveSeqRef.current[targetBackendId] = nextSeq;

      noteDebounceTimerRef.current = window.setTimeout(() => {
        noteDebounceTimerRef.current = null;
        setIsSavingScreeningUpdate(true);
        void updateScreening(targetBackendId, { doctor_note: note })
          .then((saved) => {
            if (noteSaveSeqRef.current[targetBackendId] !== nextSeq) return;
            setSessionScreenings((prev) =>
              prev.map((rec) =>
                rec.referenceId === targetRef
                  ? { ...rec, doctorNote: saved.doctor_note }
                  : rec
              )
            );
          })
          .catch((err) => {
            if (noteSaveSeqRef.current[targetBackendId] !== nextSeq) return;
            setScreeningSaveError(
              err instanceof Error
                ? `Failed to save clinician note: ${err.message}`
                : "Failed to save clinician note. Please try again."
            );
            setSessionScreenings((prev) =>
              prev.map((rec) =>
                rec.referenceId === targetRef
                  ? { ...rec, doctorNote: previousNote }
                  : rec
              )
            );
          })
          .finally(() => {
            if (noteSaveSeqRef.current[targetBackendId] === nextSeq) {
              setIsSavingScreeningUpdate(false);
            }
          });
      }, NOTE_SAVE_DEBOUNCE_MS);
    },
    [currentRefId]
  );

  const setCurrentClinicianReviewed = useCallback(
    (reviewed: boolean) => {
      const targetRec =
        screeningsRef.current.find((rec) => rec.referenceId === currentRefId) ??
        screeningsRef.current[0] ??
        null;
      if (!targetRec) return;

      const targetRef = targetRec.referenceId;
      const targetBackendId = targetRec.screeningRecordId ?? null;
      const prevReviewed = targetRec.clinicianReviewed;
      const prevReviewedAt = targetRec.clinicianReviewedAtIso;

      setScreeningSaveError(null);
      setSessionScreenings((prev) =>
        prev.map((rec) =>
          rec.referenceId === targetRef
            ? {
                ...rec,
                clinicianReviewed: reviewed,
                clinicianReviewedAtIso: reviewed ? new Date().toISOString() : null,
              }
            : rec
        )
      );

      if (!targetBackendId) return;

      const nextSeq = (reviewSaveSeqRef.current[targetBackendId] ?? 0) + 1;
      reviewSaveSeqRef.current[targetBackendId] = nextSeq;
      setIsSavingScreeningUpdate(true);

      void updateScreening(targetBackendId, { clinician_reviewed: reviewed })
        .then((saved) => {
          if (reviewSaveSeqRef.current[targetBackendId] !== nextSeq) return;
          setSessionScreenings((prev) =>
            prev.map((rec) =>
              rec.referenceId === targetRef
                ? {
                    ...rec,
                    clinicianReviewed: saved.clinician_reviewed,
                    clinicianReviewedAtIso: saved.clinician_reviewed_at,
                  }
                : rec
            )
          );
        })
        .catch((err) => {
          if (reviewSaveSeqRef.current[targetBackendId] !== nextSeq) return;
          setScreeningSaveError(
            err instanceof Error
              ? `Failed to update review status: ${err.message}`
              : "Failed to update review status. Please try again."
          );
          setSessionScreenings((prev) =>
            prev.map((rec) =>
              rec.referenceId === targetRef
                ? {
                    ...rec,
                    clinicianReviewed: prevReviewed,
                    clinicianReviewedAtIso: prevReviewedAt,
                  }
                : rec
            )
          );
        })
        .finally(() => {
          if (reviewSaveSeqRef.current[targetBackendId] === nextSeq) {
            setIsSavingScreeningUpdate(false);
          }
        });
    },
    [currentRefId]
  );

  const signOut = useCallback(async () => {
    if (noteDebounceTimerRef.current !== null) {
      window.clearTimeout(noteDebounceTimerRef.current);
      noteDebounceTimerRef.current = null;
    }
    await submitClinicalLogout();
    setIsAuthenticated(false);
    setAuthenticatedDoctor(null);
    setProfile(DEFAULT_PROFILE);
    setDraftPatient(EMPTY_PATIENT);
    setPatients([]);
    setSessionScreenings([]);
    setCurrentRefId(null);
    setClinicalDataError(null);
    setScreeningSaveError(null);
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
        selectExistingPatientForScreening,
        sessionScreenings,
        currentScreening,
        selectScreening,
        recordNewScreening,
        updateCurrentDoctorNote,
        setCurrentClinicianReviewed,
        isSavingScreeningUpdate,
        screeningSaveError,
        clearScreeningSaveError,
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
