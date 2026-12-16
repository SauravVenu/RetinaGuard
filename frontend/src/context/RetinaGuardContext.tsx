"use client";

import React, { createContext, useCallback, useContext, useState } from "react";
import type {
  AppSection,
  DashboardTab,
  HospitalProfile,
  PatientDetails,
  PredictionResponse,
  ScreeningRecord,
} from "@/types/screening";

interface RetinaGuardContextValue {
  activeSection: AppSection;
  setActiveSection: (section: AppSection) => void;
  dashboardTab: DashboardTab;
  setDashboardTab: (tab: DashboardTab) => void;
  profile: HospitalProfile;
  updateProfile: (patch: Partial<HospitalProfile>) => void;
  draftPatient: PatientDetails;
  updateDraftPatient: (patch: Partial<PatientDetails>) => void;
  resetDraftPatient: () => void;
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
  signOut: () => void;
}

const DEFAULT_PROFILE: HospitalProfile = {
  hospitalName: "RetinaGuard Clinical Center",
  department: "Ophthalmology",
  doctorName: "",
  hospitalIdOrEmail: "",
};

const EMPTY_PATIENT: PatientDetails = {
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

export function RetinaGuardProvider({ children }: { children: React.ReactNode }) {
  const [activeSection, setActiveSection] = useState<AppSection>("home");
  const [dashboardTab, setDashboardTab] = useState<DashboardTab>("overview");
  const [profile, setProfile] = useState<HospitalProfile>(DEFAULT_PROFILE);
  const [draftPatient, setDraftPatient] = useState<PatientDetails>(EMPTY_PATIENT);
  const [sessionScreenings, setSessionScreenings] = useState<ScreeningRecord[]>([]);
  const [currentRefId, setCurrentRefId] = useState<string | null>(null);

  const updateProfile = useCallback((patch: Partial<HospitalProfile>) => {
    setProfile((prev) => ({ ...prev, ...patch }));
  }, []);

  const updateDraftPatient = useCallback((patch: Partial<PatientDetails>) => {
    setDraftPatient((prev) => ({ ...prev, ...patch }));
  }, []);

  const resetDraftPatient = useCallback(() => {
    setDraftPatient(EMPTY_PATIENT);
  }, []);

  const recordNewScreening = useCallback(
    (input: {
      fileName: string;
      fileSizeBytes: number;
      originalImageDataUrl: string;
      result: PredictionResponse;
    }): ScreeningRecord => {
      const record: ScreeningRecord = {
        referenceId: generateScreeningReference(),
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
      setSessionScreenings((prev) => [record, ...prev]);
      setCurrentRefId(record.referenceId);
      return record;
    },
    [draftPatient]
  );

  const selectScreening = useCallback((referenceId: string, nextSection?: AppSection) => {
    setCurrentRefId(referenceId);
    if (nextSection) {
      setActiveSection(nextSection);
    }
  }, []);

  const updateCurrentDoctorNote = useCallback(
    (note: string) => {
      if (!currentRefId) return;
      setSessionScreenings((prev) =>
        prev.map((rec) => (rec.referenceId === currentRefId ? { ...rec, doctorNote: note } : rec))
      );
    },
    [currentRefId]
  );

  const setCurrentClinicianReviewed = useCallback(
    (reviewed: boolean) => {
      if (!currentRefId) return;
      setSessionScreenings((prev) =>
        prev.map((rec) =>
          rec.referenceId === currentRefId
            ? {
                ...rec,
                clinicianReviewed: reviewed,
                clinicianReviewedAtIso: reviewed ? new Date().toISOString() : null,
              }
            : rec
        )
      );
    },
    [currentRefId]
  );

  const signOut = useCallback(() => {
    setActiveSection("home");
    setDashboardTab("overview");
  }, []);

  const currentScreening =
    sessionScreenings.find((rec) => rec.referenceId === currentRefId) ??
    sessionScreenings[0] ??
    null;

  return (
    <RetinaGuardContext.Provider
      value={{
        activeSection,
        setActiveSection,
        dashboardTab,
        setDashboardTab,
        profile,
        updateProfile,
        draftPatient,
        updateDraftPatient,
        resetDraftPatient,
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
