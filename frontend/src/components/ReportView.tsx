"use client";

import React, { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Loader2,
} from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import { hasValidPersistedPatient, validatePatientDetails } from "@/utils/patientValidation";
import { uploadScreeningReportPdf } from "@/services/api";
import {
  getClinicalInterpretation,
  SHORT_CLINICAL_DISCLAIMER,
} from "@/services/clinicalInterpretation";
import {
  buildClinicalPdfReport,
  formatReviewerDoctorId,
  formatReviewerLabel,
  triggerClinicalPdfDownload,
} from "@/services/pdfReport";

function formatDateLong(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-US", {
    year: "numeric",
    month: "long",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function ReportView() {
  const {
    currentScreening,
    profile,
    setActiveSection,
    updateCurrentDoctorNote,
    setCurrentClinicianReviewed,
    isSavingScreeningUpdate,
    screeningSaveError,
  } = useRetinaGuard();

  const [isGenerating, setIsGenerating] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [pdfSuccessMsg, setPdfSuccessMsg] = useState<string | null>(null);
  const generatingLockRef = useRef(false);

  if (!currentScreening) {
    return (
      <section className="rg-card">
        <div className="rg-empty-state">
          <p className="rg-empty-text">No screening available for report generation.</p>
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            onClick={() => setActiveSection("dashboard")}
          >
            <span>Go to Dashboard</span>
          </button>
        </div>
      </section>
    );
  }

  const {
    referenceId,
    timestampIso,
    patient,
    originalImageDataUrl,
    result,
    doctorNote,
    clinicianReviewed,
  } = currentScreening;

  const clinicalGuide = getClinicalInterpretation(result.predicted_grade, {
    isUncertain: Boolean(result.uncertainty?.is_uncertain),
  });

  const reviewerLabel = formatReviewerLabel(currentScreening);
  const reviewerIdLabel = formatReviewerDoctorId(currentScreening);
  const isSavingReviewerDetails = Boolean(clinicianReviewed && isSavingScreeningUpdate);
  const hasPersistedReviewer = Boolean(
    !isSavingScreeningUpdate && reviewerLabel && reviewerIdLabel
  );

  const handleGeneratePdf = async () => {
    if (generatingLockRef.current) return;
    if (isSavingReviewerDetails) {
      setPdfError("Saving reviewer details. Please wait before generating the PDF.");
      return;
    }
    if (clinicianReviewed && !hasPersistedReviewer) {
      setPdfError(
        "Cannot generate reviewed PDF: reviewing doctor name and Doctor ID have not finished saving to the server."
      );
      return;
    }
    const patientCheck = validatePatientDetails(currentScreening.patient);
    const hasPersistedPatient = hasValidPersistedPatient(currentScreening.patient);
    const hasUploadedImage = Boolean(
      currentScreening.originalImageDataUrl && currentScreening.originalImageDataUrl.trim()
    );
    const hasValidPrediction = Boolean(
      currentScreening.screeningRecordId?.trim() &&
        typeof currentScreening.result?.predicted_grade === "number" &&
        currentScreening.result.predicted_grade >= 0 &&
        currentScreening.result.predicted_grade <= 4
    );
    if (!hasPersistedPatient || !hasUploadedImage || !hasValidPrediction) {
      setPdfError(
        !hasPersistedPatient
          ? `Cannot generate PDF: ${patientCheck.error || "Valid persisted patient details are required."}`
          : !hasUploadedImage
          ? "Cannot generate PDF: an uploaded retinal image is required."
          : "Cannot generate PDF: a completed, persisted screening record is required."
      );
      return;
    }
    generatingLockRef.current = true;
    setIsGenerating(true);
    setPdfError(null);
    setPdfSuccessMsg(null);

    try {
      // 1. Build PDF Blob in memory without triggering browser download yet.
      const pdfResult = await buildClinicalPdfReport(currentScreening, profile);
      // 2. Backend validates patient, screening, and private storage image before archiving.
      await uploadScreeningReportPdf(
        currentScreening.screeningRecordId!,
        pdfResult.blob,
        pdfResult.filename
      );
      // 3. Only trigger browser download AFTER backend validation & archiving succeed.
      triggerClinicalPdfDownload(pdfResult);
      setPdfSuccessMsg(
        `PDF archived and downloaded: ${pdfResult.filename} (${(pdfResult.sizeBytes / 1024).toFixed(1)} KB).`
      );
    } catch (err) {
      setPdfError(
        err instanceof Error
          ? `Report generation blocked: ${err.message}`
          : "Report generation failed backend validation. PDF was not downloaded."
      );
    } finally {
      generatingLockRef.current = false;
      setIsGenerating(false);
    }
  };

  return (
    <div className="rg-stack">
      <div className="rg-section-toolbar">
        <div className="rg-results-actions">
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            disabled={isGenerating || isSavingReviewerDetails}
            aria-busy={isGenerating || isSavingReviewerDetails}
            onClick={() => void handleGeneratePdf()}
          >
            {isGenerating ? (
              <>
                <Loader2 size={15} className="rg-spin" aria-hidden="true" />
                <span>Generating PDF...</span>
              </>
            ) : (
              <>
                <FileText size={15} aria-hidden="true" />
                <span>Generate PDF</span>
              </>
            )}
          </button>
        </div>
      </div>

      {isSavingReviewerDetails && (
        <div className="rg-inline-alert is-info" role="status">
          <Loader2 size={16} className="rg-spin" aria-hidden="true" />
          <span>Saving reviewer details. Please wait before generating the PDF.</span>
        </div>
      )}

      {pdfError && (
        <div className="rg-inline-alert is-error" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <span>{pdfError}</span>
        </div>
      )}

      {pdfSuccessMsg && (
        <div className="rg-inline-alert is-info" role="status">
          <CheckCircle2 size={16} aria-hidden="true" />
          <span>{pdfSuccessMsg}</span>
        </div>
      )}

      <div className="rg-report-layout">
        <section className="rg-card" aria-label="Clinician assessment">
          <h2 className="rg-card-title">Clinician Assessment</h2>

          <div className="rg-input-group" style={{ marginTop: 14 }}>
            <label htmlFor="doctor-clinical-note">Clinician Note</label>
            <textarea
              id="doctor-clinical-note"
              className="rg-textarea"
              rows={6}
              placeholder="Enter clinical findings or follow-up recommendations..."
              value={doctorNote}
              onChange={(e) => {
                updateCurrentDoctorNote(e.target.value);
                setPdfSuccessMsg(null);
              }}
            />
          </div>

          <label className="rg-checkbox-row rg-review-confirm">
            <input
              type="checkbox"
              checked={clinicianReviewed}
              onChange={(e) => {
                setCurrentClinicianReviewed(e.target.checked);
                setPdfSuccessMsg(null);
              }}
            />
            <span>Mark report as reviewed by clinician</span>
          </label>

          {screeningSaveError && (
            <div className="rg-inline-alert is-error" role="alert" style={{ marginTop: 12 }}>
              <AlertCircle size={16} aria-hidden="true" />
              <span>{screeningSaveError}</span>
            </div>
          )}
        </section>

        <article className="rg-report-sheet" aria-label="Report preview">
          <header className="rg-sheet-header">
            <div>
              <div className="rg-sheet-brand">RetinaGuard</div>
              <div className="rg-sheet-sub">{profile.hospitalName}</div>
            </div>
            <div className="rg-sheet-ref">
              <div className="rg-mono">{referenceId}</div>
              <div>{formatDateLong(timestampIso)}</div>
              {clinicianReviewed ? (
                <>
                  <span className="rg-sheet-badge">
                    {reviewerLabel || "Saving reviewer details..."}
                  </span>
                  {reviewerIdLabel && (
                    <div className="rg-sheet-reviewer-id" style={{ fontSize: "0.78rem", marginTop: 2 }}>
                      {reviewerIdLabel}
                    </div>
                  )}
                </>
              ) : (
                <span className="rg-sheet-badge">Draft — Not Reviewed</span>
              )}
            </div>
          </header>

          <div className="rg-sheet-body">
            <dl className="rg-sheet-meta">
              <div>
                <dt>Patient Name</dt>
                <dd>{patient.patientName || "—"}</dd>
              </div>
              <div>
                <dt>Patient ID</dt>
                <dd className="rg-mono">{patient.patientId || "—"}</dd>
              </div>
              <div>
                <dt>Age / Sex</dt>
                <dd>
                  {[patient.age ? `${patient.age} yrs` : null, patient.sex || null]
                    .filter(Boolean)
                    .join(" · ") || "—"}
                </dd>
              </div>
              <div>
                <dt>Eye / Clinician</dt>
                <dd>
                  {patient.eye}
                  {currentScreening.performedByDoctorName || profile.doctorName
                    ? ` · ${currentScreening.performedByDoctorName || profile.doctorName}`
                    : ""}
                </dd>
              </div>
            </dl>

            <div className="rg-sheet-grade">
              <div>
                <div className="rg-sheet-grade-label">Predicted DR Grade</div>
                <div className="rg-sheet-grade-val">
                  Grade {result.predicted_grade} — {result.predicted_label}
                </div>
              </div>
              <div className="rg-sheet-conf rg-mono">
                {(result.confidence * 100).toFixed(1)}%
              </div>
            </div>

            <div className="rg-sheet-images">
              <figure>
                <img src={originalImageDataUrl} alt="Original retinal photograph in report" />
                <figcaption>Original Retinal Photograph</figcaption>
              </figure>
              <figure>
                <img
                  src={
                    result.explainability.gradcam_overlay_data_uri ||
                    result.explainability.preprocessed_image_data_uri
                  }
                  alt="Grad-CAM visual overlay in report"
                />
                <figcaption>
                  {result.explainability.gradcam_overlay_data_uri
                    ? "Grad-CAM Overlay"
                    : "Retinal Image View"}
                </figcaption>
              </figure>
            </div>

            <div className="rg-sheet-section">
              <h4>Five-Class Probabilities</h4>
              <div className="rg-sheet-probs">
                {result.probabilities.map((p) => (
                  <div key={p.grade} className="rg-sheet-prob-row">
                    <span>
                      {p.grade}: {p.label}
                    </span>
                    <span className="rg-mono">{(p.probability * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rg-sheet-section rg-clinical-interp">
              <h4>Clinical Interpretation</h4>

              <div className="rg-interp-block">
                <h5>A. Predicted Clinical Classification</h5>
                <p>
                  <strong>{clinicalGuide.classificationTitle}.</strong>{" "}
                  {clinicalGuide.predictedClassification}
                </p>
              </div>

              <div className="rg-interp-block">
                <h5>B. Medical Interpretation</h5>
                <p>{clinicalGuide.medicalInterpretation}</p>
              </div>

              <div className="rg-interp-block">
                <h5>C. Clinical Significance</h5>
                <p>{clinicalGuide.clinicalSignificance}</p>
              </div>

              <div className="rg-interp-block">
                <h5>D. Recommended Clinical Review</h5>
                <p>{clinicalGuide.recommendedClinicalReview}</p>
              </div>
            </div>

            <div className="rg-sheet-section">
              <h4>Clinician Note</h4>
              <p className="rg-sheet-note-box">
                {doctorNote.trim() || "No clinical note entered."}
              </p>
            </div>

            <footer className="rg-sheet-disclaimer">
              {SHORT_CLINICAL_DISCLAIMER}
            </footer>
          </div>
        </article>
      </div>
    </div>
  );
}
