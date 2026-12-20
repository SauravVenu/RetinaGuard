"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ArrowRight, FileText, History, ShieldCheck } from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import {
  approveDoctorAccount,
  disableDoctorAccount,
  listHospitalDoctors,
  rejectDoctorAccount,
  type AuthenticatedDoctor,
} from "@/services/auth";
import type { BackendPatient, PatientDetails } from "@/types/screening";

const DASHBOARD_SLIDES = [
  "/images/dashboard-1.jpg",
  "/images/dashboard-2.jpg",
  "/images/dashboard-3.jpg",
  "/images/dashboard-4.jpg",
  "/images/dashboard-5.jpg",
];

const DASHBOARD_SLIDE_INTERVAL_MS = 2500;

function formatShortTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function DashboardView() {
  const {
    authenticatedDoctor,
    dashboardTab,
    setActiveSection,
    profile,
    draftPatient,
    updateDraftPatient,
    selectedPatient,
    isSearchingPatient,
    patientLookupError,
    lookupPatientAndLoadHistory,
    clearSelectedPatient,
    saveOrSelectDraftPatient,
    selectExistingPatientForScreening,
    isLoadingClinicalData,
    clinicalDataError,
    sessionScreenings,
    selectScreening,
  } = useRetinaGuard();

  const [lookupPatientIdInput, setLookupPatientIdInput] = useState("");
  const [lookupStatusMsg, setLookupStatusMsg] = useState<string | null>(null);
  const [patientError, setPatientError] = useState<string | null>(null);
  const [conflictingPatient, setConflictingPatient] = useState<BackendPatient | null>(null);
  const [isSavingPatient, setIsSavingPatient] = useState(false);
  const [slideIndex, setSlideIndex] = useState(0);

  // Clear local lookup input/messages whenever the authenticated doctor changes
  useEffect(() => {
    setLookupPatientIdInput("");
    setLookupStatusMsg(null);
    setPatientError(null);
    setConflictingPatient(null);
  }, [authenticatedDoctor?.id]);

  const formatPerformingDoctor = (rec: {
    performedByDoctorName?: string | null;
    performedByDoctorId?: string | null;
  }): string => {
    if (rec.performedByDoctorName && rec.performedByDoctorId) {
      return `${rec.performedByDoctorName} (${rec.performedByDoctorId})`;
    }
    return rec.performedByDoctorName || rec.performedByDoctorId || "—";
  };

  const handleLookupPatient = async (e: React.FormEvent) => {
    e.preventDefault();
    setLookupStatusMsg(null);
    setPatientError(null);
    setConflictingPatient(null);
    const cleaned = lookupPatientIdInput.trim();
    if (!cleaned) return;
    const outcome = await lookupPatientAndLoadHistory(cleaned);
    if (outcome.error) return;
    if (outcome.found && outcome.patient) {
      setLookupStatusMsg(
        `Loaded patient ${outcome.patient.full_name} (ID: ${outcome.patient.hospital_patient_id}).`
      );
    } else {
      updateDraftPatient({ patientRecordId: null, patientId: cleaned });
      setLookupStatusMsg(
        `No existing record found for Patient ID "${cleaned}" in your hospital. Enter patient details below to register and screen.`
      );
    }
  };

  // Hospital-admin doctor approvals state
  const [hospitalDoctors, setHospitalDoctors] = useState<AuthenticatedDoctor[]>([]);
  const [isLoadingDoctors, setIsLoadingDoctors] = useState(false);
  const [adminError, setAdminError] = useState<string | null>(null);
  const [adminNotice, setAdminNotice] = useState<string | null>(null);
  const [busyDoctorId, setBusyDoctorId] = useState<string | null>(null);

  const loadHospitalDoctors = useCallback(async () => {
    if (authenticatedDoctor?.role !== "hospital_admin") return;
    setIsLoadingDoctors(true);
    setAdminError(null);
    try {
      const list = await listHospitalDoctors();
      setHospitalDoctors(list);
    } catch (err) {
      setAdminError(
        err instanceof Error ? err.message : "Failed to load hospital doctor accounts."
      );
    } finally {
      setIsLoadingDoctors(false);
    }
  }, [authenticatedDoctor?.role]);

  useEffect(() => {
    if (dashboardTab === "approvals" && authenticatedDoctor?.role === "hospital_admin") {
      void loadHospitalDoctors();
    }
  }, [dashboardTab, authenticatedDoctor?.role, loadHospitalDoctors]);

  const handleDoctorDecision = async (
    doctorId: string,
    action: "approve" | "reject" | "disable"
  ) => {
    setBusyDoctorId(doctorId);
    setAdminError(null);
    setAdminNotice(null);
    try {
      const res =
        action === "approve"
          ? await approveDoctorAccount(doctorId)
          : action === "reject"
          ? await rejectDoctorAccount(doctorId)
          : await disableDoctorAccount(doctorId);
      setAdminNotice(res.message);
      setHospitalDoctors((prev) =>
        prev.map((doc) => (doc.id === doctorId ? res.doctor : doc))
      );
    } catch (err) {
      setAdminError(err instanceof Error ? err.message : `Failed to ${action} doctor account.`);
    } finally {
      setBusyDoctorId(null);
    }
  };

  // Single shared 2.5-second slideshow timer for the entire dashboard canvas
  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (mediaQuery.matches) return;

    const timer = window.setInterval(() => {
      setSlideIndex((prev) => (prev + 1) % DASHBOARD_SLIDES.length);
    }, DASHBOARD_SLIDE_INTERVAL_MS);

    return () => window.clearInterval(timer);
  }, []);

  const handleStartScreening = async (e: React.FormEvent) => {
    e.preventDefault();
    setPatientError(null);
    setConflictingPatient(null);

    if (!draftPatient.patientName.trim()) {
      setPatientError("Enter the patient name to start a screening.");
      return;
    }
    if (!draftPatient.patientId.trim()) {
      setPatientError("Enter the patient ID to start a screening.");
      return;
    }

    setIsSavingPatient(true);
    const outcome = await saveOrSelectDraftPatient();
    setIsSavingPatient(false);

    if (!outcome.ok) {
      if (outcome.requiresConfirmation && outcome.existingPatient) {
        setConflictingPatient(outcome.existingPatient);
      }
      setPatientError(outcome.error || "Unable to save patient details.");
      return;
    }

    setActiveSection("upload");
  };

  const handleUseExistingPatient = () => {
    if (!conflictingPatient) return;
    selectExistingPatientForScreening(conflictingPatient);
    setConflictingPatient(null);
    setPatientError(null);
    setActiveSection("upload");
  };

  const handleConfirmOverwritePatient = async () => {
    setIsSavingPatient(true);
    setPatientError(null);
    const outcome = await saveOrSelectDraftPatient({ overwriteExisting: true });
    setIsSavingPatient(false);
    if (!outcome.ok) {
      setPatientError(outcome.error || "Unable to update patient details.");
      return;
    }
    setConflictingPatient(null);
    setActiveSection("upload");
  };

  if (dashboardTab === "approvals") {
    if (authenticatedDoctor?.role !== "hospital_admin") {
      return (
        <section className="rg-card">
          <div className="rg-empty-state">
            <div className="rg-empty-icon">
              <ShieldCheck size={22} />
            </div>
            <p className="rg-empty-text">
              Hospital administrator privileges are required to manage doctor approvals.
            </p>
          </div>
        </section>
      );
    }

    return (
      <section className="rg-card">
        <div className="rg-card-head">
          <h2 className="rg-card-title">Doctor Approvals</h2>
          <button
            type="button"
            className="rg-btn rg-btn-secondary"
            disabled={isLoadingDoctors}
            onClick={() => void loadHospitalDoctors()}
          >
            {isLoadingDoctors ? "Refreshing..." : "Refresh"}
          </button>
        </div>

        {adminError && (
          <div className="rg-inline-alert is-error" role="alert" style={{ marginBottom: 14 }}>
            <span>{adminError}</span>
          </div>
        )}

        {adminNotice && (
          <div className="rg-inline-alert is-info" role="status" style={{ marginBottom: 14 }}>
            <span>{adminNotice}</span>
          </div>
        )}

        {isLoadingDoctors && hospitalDoctors.length === 0 ? (
          <p className="rg-empty-text">Loading doctor accounts...</p>
        ) : hospitalDoctors.length === 0 ? (
          <div className="rg-empty-state">
            <div className="rg-empty-icon">
              <ShieldCheck size={22} />
            </div>
            <p className="rg-empty-text">No doctor accounts found for your hospital.</p>
          </div>
        ) : (
          <div className="rg-table-wrap">
            <table className="rg-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Doctor ID</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Registered</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {hospitalDoctors.map((doc) => {
                  const isSelf = doc.id === authenticatedDoctor.id;
                  const isBusy = busyDoctorId === doc.id;
                  return (
                    <tr key={doc.id}>
                      <td>{doc.full_name}</td>
                      <td className="rg-mono">{doc.hospital_login_id}</td>
                      <td>{doc.role === "hospital_admin" ? "Hospital Admin" : "Doctor"}</td>
                      <td style={{ textTransform: "capitalize" }}>{doc.status}</td>
                      <td>{formatShortTime(doc.created_at)}</td>
                      <td>
                        <div className="rg-table-actions">
                          {doc.status === "pending" && !isSelf && (
                            <>
                              <button
                                type="button"
                                className="rg-btn rg-btn-sm rg-btn-primary"
                                disabled={isBusy}
                                onClick={() => void handleDoctorDecision(doc.id, "approve")}
                              >
                                Approve
                              </button>
                              <button
                                type="button"
                                className="rg-btn rg-btn-sm rg-btn-secondary"
                                disabled={isBusy}
                                onClick={() => void handleDoctorDecision(doc.id, "reject")}
                              >
                                Reject
                              </button>
                            </>
                          )}
                          {doc.status === "active" && !isSelf && (
                            <button
                              type="button"
                              className="rg-btn rg-btn-sm rg-btn-secondary"
                              disabled={isBusy}
                              onClick={() => void handleDoctorDecision(doc.id, "disable")}
                            >
                              Disable
                            </button>
                          )}
                          {(isSelf || doc.status === "rejected" || doc.status === "disabled") && (
                            <span className="rg-mono">—</span>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    );
  }

  if (dashboardTab === "history" || dashboardTab === "reports") {
    const isReports = dashboardTab === "reports";
    return (
      <section className="rg-card">
        <div className="rg-card-head">
          <h2 className="rg-card-title">
            {isReports ? "Reports" : "Screening History"}
          </h2>
          <div className="rg-table-actions">
            {selectedPatient && (
              <button
                type="button"
                className="rg-btn rg-btn-secondary"
                onClick={() => {
                  clearSelectedPatient();
                  setLookupPatientIdInput("");
                  setLookupStatusMsg(null);
                }}
              >
                Clear Patient
              </button>
            )}
            <button
              type="button"
              className="rg-btn rg-btn-primary"
              onClick={() => setActiveSection("upload")}
            >
              New Screening
            </button>
          </div>
        </div>

        <form
          onSubmit={handleLookupPatient}
          noValidate
          className="rg-patient-form"
          style={{ marginBottom: 16 }}
        >
          <div className="rg-patient-row-primary">
            <div className="rg-input-group">
              <label htmlFor="history-patient-lookup">Patient Hospital ID</label>
              <input
                id="history-patient-lookup"
                type="text"
                placeholder="Enter exact Patient Hospital ID (e.g. 123456)"
                value={lookupPatientIdInput}
                onChange={(e) => setLookupPatientIdInput(e.target.value)}
                required
              />
            </div>
            <div className="rg-input-group" style={{ justifyContent: "flex-end" }}>
              <button
                type="submit"
                className="rg-btn rg-btn-primary"
                disabled={isSearchingPatient}
              >
                {isSearchingPatient ? "Searching..." : "Look Up Patient"}
              </button>
            </div>
          </div>
        </form>

        {(patientLookupError || clinicalDataError) && (
          <div className="rg-inline-alert is-error" role="alert" style={{ marginBottom: 14 }}>
            <span>{patientLookupError || clinicalDataError}</span>
          </div>
        )}

        {lookupStatusMsg && (
          <div className="rg-inline-alert is-info" role="status" style={{ marginBottom: 14 }}>
            <span>{lookupStatusMsg}</span>
          </div>
        )}

        {!selectedPatient ? (
          <div className="rg-empty-state">
            <div className="rg-empty-icon">
              {isReports ? <FileText size={22} /> : <History size={22} />}
            </div>
            <p className="rg-empty-text">
              Enter a Patient Hospital ID above to retrieve that patient&apos;s{" "}
              {isReports ? "reports" : "screening history"}.
            </p>
          </div>
        ) : isLoadingClinicalData && sessionScreenings.length === 0 ? (
          <p className="rg-empty-text">Loading patient screening history...</p>
        ) : sessionScreenings.length === 0 ? (
          <div className="rg-empty-state">
            <div className="rg-empty-icon">
              {isReports ? <FileText size={22} /> : <History size={22} />}
            </div>
            <p className="rg-empty-text">
              {isReports
                ? `No reports have been created yet for ${selectedPatient.full_name} (${selectedPatient.hospital_patient_id}).`
                : `No screenings recorded yet for ${selectedPatient.full_name} (${selectedPatient.hospital_patient_id}).`}
            </p>
          </div>
        ) : (
          <div className="rg-table-wrap">
            <table className="rg-table">
              <thead>
                <tr>
                  <th>Reference</th>
                  <th>Patient</th>
                  <th>Patient ID</th>
                  <th>Eye</th>
                  <th>Grade</th>
                  <th>Screened By</th>
                  <th>Date</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {sessionScreenings.map((rec) => (
                  <tr key={rec.referenceId}>
                    <td className="rg-mono">{rec.referenceId}</td>
                    <td>{rec.patient.patientName || "—"}</td>
                    <td className="rg-mono">{rec.patient.patientId || "—"}</td>
                    <td>{rec.patient.eye}</td>
                    <td>
                      Grade {rec.result.predicted_grade} ({rec.result.predicted_label})
                    </td>
                    <td>{formatPerformingDoctor(rec)}</td>
                    <td>{formatShortTime(rec.timestampIso)}</td>
                    <td>
                      <div className="rg-table-actions">
                        <button
                          type="button"
                          className="rg-btn rg-btn-sm rg-btn-secondary"
                          onClick={() => selectScreening(rec.referenceId, "results")}
                        >
                          Results
                        </button>
                        <button
                          type="button"
                          className="rg-btn rg-btn-sm rg-btn-primary"
                          onClick={() => selectScreening(rec.referenceId, "report")}
                        >
                          Report
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    );
  }

  // Default: Doctor Dashboard with ONE continuous parent photographic background
  return (
    <div className="rg-dashboard-canvas">
      <div className="rg-dashboard-bg" aria-hidden="true">
        {DASHBOARD_SLIDES.map((src, idx) => (
          <div
            key={src}
            className={`rg-dashboard-slide ${idx === slideIndex ? "is-active" : ""}`}
            style={{ backgroundImage: `url(${src})` }}
          />
        ))}
        <div className="rg-dashboard-scrim" />
      </div>

      <div className="rg-dashboard-inner">
        <div className="rg-dashboard-glass-stack">
          {/* 1. Welcome section */}
          <section className="rg-glass-section rg-glass-welcome" aria-label="Welcome">
            <h2 className="rg-welcome-heading">
              Welcome{profile.doctorName ? `, ${profile.doctorName}` : ""}
            </h2>
            <p className="rg-welcome-caption">
              Enter patient details below to begin a retinal screening.
            </p>
          </section>

          {/* 2. Patient Details section */}
          <section className="rg-glass-section" aria-label="Patient details">
            <div className="rg-card-head" style={{ marginBottom: 12 }}>
              <h3 className="rg-card-title">Patient Details</h3>
              {selectedPatient && (
                <button
                  type="button"
                  className="rg-btn rg-btn-sm rg-btn-secondary"
                  onClick={() => {
                    clearSelectedPatient();
                    setLookupPatientIdInput("");
                    setLookupStatusMsg(null);
                  }}
                >
                  Clear Patient
                </button>
              )}
            </div>

            <form
              onSubmit={handleLookupPatient}
              noValidate
              className="rg-patient-form"
              style={{ marginBottom: 14 }}
            >
              <div className="rg-patient-row-primary">
                <div className="rg-input-group">
                  <label htmlFor="dashboard-patient-lookup">
                    Look Up Existing Patient by Hospital ID
                  </label>
                  <input
                    id="dashboard-patient-lookup"
                    type="text"
                    placeholder="Enter exact Patient Hospital ID (e.g. 123456)"
                    value={lookupPatientIdInput}
                    onChange={(e) => setLookupPatientIdInput(e.target.value)}
                  />
                </div>
                <div className="rg-input-group" style={{ justifyContent: "flex-end" }}>
                  <button
                    type="submit"
                    className="rg-btn rg-btn-secondary"
                    disabled={isSearchingPatient}
                  >
                    {isSearchingPatient ? "Searching..." : "Retrieve Patient History"}
                  </button>
                </div>
              </div>
            </form>

            {patientLookupError && (
              <div className="rg-form-message is-error" role="alert">
                {patientLookupError}
              </div>
            )}

            {lookupStatusMsg && (
              <div className="rg-form-message is-status" role="status">
                {lookupStatusMsg}
              </div>
            )}

            {patientError && (
              <div className="rg-form-message is-error" role="alert">
                <div>{patientError}</div>
                {conflictingPatient && (
                  <div className="rg-table-actions" style={{ marginTop: 10 }}>
                    <button
                      type="button"
                      className="rg-btn rg-btn-sm rg-btn-secondary"
                      disabled={isSavingPatient}
                      onClick={handleUseExistingPatient}
                    >
                      Use Existing Record
                    </button>
                    <button
                      type="button"
                      className="rg-btn rg-btn-sm rg-btn-primary"
                      disabled={isSavingPatient}
                      onClick={() => void handleConfirmOverwritePatient()}
                    >
                      Update Patient Details
                    </button>
                  </div>
                )}
              </div>
            )}

            <form onSubmit={handleStartScreening} noValidate className="rg-patient-form">
              <div className="rg-patient-row-primary">
                <div className="rg-input-group">
                  <label htmlFor="patient-name">Patient Name</label>
                  <input
                    id="patient-name"
                    type="text"
                    placeholder="Full name"
                    value={draftPatient.patientName}
                    onChange={(e) => updateDraftPatient({ patientName: e.target.value })}
                    required
                  />
                </div>

                <div className="rg-input-group">
                  <label htmlFor="patient-id">Patient ID</label>
                  <input
                    id="patient-id"
                    type="text"
                    placeholder="MRN / Hospital Patient ID"
                    value={draftPatient.patientId}
                    onChange={(e) => updateDraftPatient({ patientId: e.target.value })}
                    required
                  />
                </div>
              </div>

              <div className="rg-patient-row-secondary">
                <div className="rg-input-group">
                  <label htmlFor="patient-age">Age</label>
                  <input
                    id="patient-age"
                    type="number"
                    min={1}
                    max={120}
                    placeholder="Years"
                    value={draftPatient.age}
                    onChange={(e) => updateDraftPatient({ age: e.target.value })}
                  />
                </div>

                <div className="rg-input-group">
                  <label htmlFor="patient-sex">Sex</label>
                  <select
                    id="patient-sex"
                    value={draftPatient.sex}
                    onChange={(e) => updateDraftPatient({ sex: e.target.value })}
                  >
                    <option value="">Select</option>
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                    <option value="Other">Other</option>
                  </select>
                </div>

                <div className="rg-input-group">
                  <label htmlFor="patient-eye">Eye</label>
                  <select
                    id="patient-eye"
                    value={draftPatient.eye}
                    onChange={(e) =>
                      updateDraftPatient({
                        eye: e.target.value as PatientDetails["eye"],
                      })
                    }
                  >
                    <option value="Right Eye (OD)">Right Eye (OD)</option>
                    <option value="Left Eye (OS)">Left Eye (OS)</option>
                    <option value="Both / Unspecified">Both / Unspecified</option>
                  </select>
                </div>
              </div>

              <div className="rg-form-actions rg-form-actions-divided">
                <button
                  type="submit"
                  className="rg-btn rg-btn-primary rg-btn-lg"
                  disabled={isSavingPatient}
                >
                  <span>{isSavingPatient ? "Saving Patient..." : "New Screening"}</span>
                  <ArrowRight size={16} aria-hidden="true" />
                </button>
              </div>
            </form>
          </section>

          {/* 3. Patient Screening History section */}
          <section className="rg-glass-section" aria-label="Patient screening history">
            <h3 className="rg-card-title">
              {selectedPatient
                ? `Screening History — ${selectedPatient.full_name} (${selectedPatient.hospital_patient_id})`
                : "Patient Screening History"}
            </h3>

            {clinicalDataError && (
              <div className="rg-form-message is-error" role="alert">
                {clinicalDataError}
              </div>
            )}

            {!selectedPatient ? (
              <p className="rg-muted-line">
                Enter a Patient Hospital ID above to retrieve that patient&apos;s previous screening
                history.
              </p>
            ) : isLoadingClinicalData && sessionScreenings.length === 0 ? (
              <p className="rg-muted-line">Loading patient screening history...</p>
            ) : sessionScreenings.length === 0 ? (
              <p className="rg-muted-line">
                No previous screenings recorded for {selectedPatient.full_name} (
                {selectedPatient.hospital_patient_id}).
              </p>
            ) : (
              <div className="rg-table-wrap rg-table-surface">
                <table className="rg-table">
                  <thead>
                    <tr>
                      <th>Patient</th>
                      <th>Patient ID</th>
                      <th>Eye</th>
                      <th>Predicted Grade</th>
                      <th>Screened By</th>
                      <th>Time</th>
                      <th>Open</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessionScreenings.map((rec) => (
                      <tr key={rec.referenceId}>
                        <td>{rec.patient.patientName || "—"}</td>
                        <td className="rg-mono">{rec.patient.patientId || "—"}</td>
                        <td>{rec.patient.eye}</td>
                        <td>
                          Grade {rec.result.predicted_grade} — {rec.result.predicted_label}
                        </td>
                        <td>{formatPerformingDoctor(rec)}</td>
                        <td>{formatShortTime(rec.timestampIso)}</td>
                        <td>
                          <div className="rg-table-actions">
                            <button
                              type="button"
                              className="rg-btn rg-btn-sm rg-btn-secondary"
                              onClick={() => selectScreening(rec.referenceId, "results")}
                            >
                              Results
                            </button>
                            <button
                              type="button"
                              className="rg-btn rg-btn-sm rg-btn-primary"
                              onClick={() => selectScreening(rec.referenceId, "report")}
                            >
                              Report
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
