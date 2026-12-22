"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Clock,
  FileText,
  Info,
} from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import {
  getClinicalInterpretation,
  SHORT_CLINICAL_DISCLAIMER,
} from "@/services/clinicalInterpretation";
import { hasValidPersistedPatient, validatePatientDetails } from "@/utils/patientValidation";

type InspectionTab = "side-by-side" | "original" | "preprocessed" | "gradcam";

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function ResultsView() {
  const {
    currentScreening,
    setActiveSection,
    artifactLoadError,
    refreshScreeningArtifact,
  } = useRetinaGuard();
  const [viewTab, setViewTab] = useState<InspectionTab>("side-by-side");
  const [reportBlockMsg, setReportBlockMsg] = useState<string | null>(null);

  if (!currentScreening) {
    return (
      <section className="rg-card">
        <div className="rg-empty-state">
          <p className="rg-empty-text">No screening results available.</p>
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            onClick={() => setActiveSection("dashboard")}
          >
            Go to Dashboard
          </button>
        </div>
      </section>
    );
  }

  const { result, originalImageDataUrl, referenceId, timestampIso, patient } = currentScreening;
  const patientValidation = validatePatientDetails(patient);
  const hasPersistedPatient = hasValidPersistedPatient(patient);
  const hasUploadedImage = Boolean(
    originalImageDataUrl || currentScreening.fileName?.trim()
  );
  const hasPersistedScreening = Boolean(
    currentScreening.screeningRecordId?.trim() &&
      typeof result?.predicted_grade === "number" &&
      result.predicted_grade >= 0 &&
      result.predicted_grade <= 4
  );
  const canGenerateReport = hasPersistedPatient && hasUploadedImage && hasPersistedScreening;
  const missingReportReason = !hasPersistedPatient
    ? patientValidation.error || "Complete and save all required patient details on the Dashboard first."
    : !hasUploadedImage
    ? "Upload a retinal fundus image before generating a report."
    : !hasPersistedScreening
    ? "Complete retinal screening analysis and persist the screening record before generating a report."
    : null;

  const handleGenerateReportClick = () => {
    if (!canGenerateReport) {
      setReportBlockMsg(
        missingReportReason || "Complete patient details, image upload, and screening analysis first."
      );
      return;
    }
    setReportBlockMsg(null);
    setActiveSection("report");
  };
  const hasGradcam = Boolean(result.explainability.gradcam_overlay_data_uri);
  const activeTab: InspectionTab =
    viewTab === "gradcam" && !hasGradcam ? "preprocessed" : viewTab;
  const clinicalGuide = getClinicalInterpretation(result.predicted_grade, {
    isUncertain: Boolean(result.uncertainty?.is_uncertain),
  });

  return (
    <div className="rg-stack">
      <div className="rg-results-topbar">
        <div className="rg-results-meta-strip">
          <span className="rg-ref-pill rg-mono">{referenceId}</span>
          {patient.patientName && (
            <span className="rg-meta-item">
              <strong>{patient.patientName}</strong>
              {patient.patientId ? ` (${patient.patientId})` : ""}
            </span>
          )}
          <span className="rg-meta-item">{patient.eye}</span>
          <span className="rg-meta-item">
            <Clock size={14} aria-hidden="true" />
            <span>{formatTimestamp(timestampIso)}</span>
          </span>
        </div>

        <div className="rg-results-actions">
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            disabled={!canGenerateReport}
            title={missingReportReason || "Generate clinical report"}
            onClick={handleGenerateReportClick}
          >
            <FileText size={15} aria-hidden="true" />
            <span>Generate Report</span>
            <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      </div>

      {(reportBlockMsg || missingReportReason) && (
        <div className="rg-alert rg-alert-warning" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{reportBlockMsg || missingReportReason}</span>
        </div>
      )}

      {/* Primary Grade Banner */}
      <section className="rg-grade-hero">
        <div>
          <div className="rg-grade-kicker">Predicted DR Severity Grade</div>
          <h2 className="rg-grade-heading">
            Grade {result.predicted_grade} — {result.predicted_label}
          </h2>
          <p className="rg-grade-interpretation">{result.interpretation}</p>
        </div>

        <div className="rg-grade-score-box">
          <div className="rg-grade-score-label">Confidence</div>
          <div className="rg-grade-score-value">{(result.confidence * 100).toFixed(1)}%</div>
        </div>
      </section>

      {artifactLoadError && (
        <div className="rg-inline-alert is-error" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{artifactLoadError}</span>
        </div>
      )}

      {result.uncertainty.is_uncertain && (
        <div className="rg-inline-alert is-warn" role="status">
          <AlertTriangle size={16} aria-hidden="true" />
          <div>
            <strong>Uncertainty Warning:</strong> Interpret with additional clinical caution.
            <ul className="rg-alert-list">
              {result.uncertainty.reasons.map((reason, i) => (
                <li key={i}>{reason}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      <div className="rg-results-grid">
        {/* Left: Retinal & Grad-CAM Viewer */}
        <section className="rg-card" aria-label="Retinal imaging and Grad-CAM">
          <h3 className="rg-card-title">Retinal Imaging &amp; Grad-CAM</h3>

          <div className="rg-tab-strip" role="tablist" aria-label="Image view mode">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "side-by-side"}
              className={`rg-tab-btn ${activeTab === "side-by-side" ? "is-active" : ""}`}
              onClick={() => setViewTab("side-by-side")}
            >
              Side-by-Side
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "original"}
              className={`rg-tab-btn ${activeTab === "original" ? "is-active" : ""}`}
              onClick={() => setViewTab("original")}
            >
              Original
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "preprocessed"}
              className={`rg-tab-btn ${activeTab === "preprocessed" ? "is-active" : ""}`}
              onClick={() => setViewTab("preprocessed")}
            >
              Preprocessed
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "gradcam"}
              disabled={!hasGradcam}
              className={`rg-tab-btn ${activeTab === "gradcam" ? "is-active" : ""}`}
              onClick={() => setViewTab("gradcam")}
            >
              Grad-CAM
            </button>
          </div>

          {activeTab === "side-by-side" ? (
            <div className="rg-dual-lightbox">
              <figure className="rg-figure">
                <div className="rg-lightbox">
                  <img
                    src={originalImageDataUrl}
                    alt="Original retinal fundus image"
                    onError={() => void refreshScreeningArtifact(referenceId, "original")}
                  />
                </div>
                <figcaption>Original Image</figcaption>
              </figure>

              <figure className="rg-figure">
                <div className="rg-lightbox">
                  {hasGradcam ? (
                    <img
                      src={result.explainability.gradcam_overlay_data_uri!}
                      alt="Grad-CAM visual attribution overlay"
                      onError={() => void refreshScreeningArtifact(referenceId, "gradcam")}
                    />
                  ) : (
                    <img
                      src={result.explainability.preprocessed_image_data_uri}
                      alt="Preprocessed retinal fundus image"
                    />
                  )}
                </div>
                <figcaption>{hasGradcam ? "Grad-CAM Overlay" : "Preprocessed Image"}</figcaption>
              </figure>
            </div>
          ) : (
            <div className="rg-lightbox">
              <img
                src={
                  activeTab === "gradcam" && result.explainability.gradcam_overlay_data_uri
                    ? result.explainability.gradcam_overlay_data_uri
                    : activeTab === "preprocessed"
                    ? result.explainability.preprocessed_image_data_uri
                    : originalImageDataUrl
                }
                alt={
                  activeTab === "gradcam"
                    ? "Grad-CAM overlay"
                    : activeTab === "preprocessed"
                    ? "Preprocessed fundus image"
                    : "Original fundus image"
                }
              />
            </div>
          )}

          {!hasGradcam && (
            <div className="rg-inline-alert is-info" role="status">
              <Info size={16} aria-hidden="true" />
              <span>Grad-CAM overlay was not requested for this screening.</span>
            </div>
          )}

          <p className="rg-explain-note">
            {result.explainability.limitation_note}
          </p>
        </section>

        {/* Right: Probabilities & Quality */}
        <div className="rg-stack">
          <section className="rg-card" aria-label="Five-class probabilities">
            <h3 className="rg-card-title">Class Probabilities</h3>

            <div className="rg-prob-bars">
              {result.probabilities.map((item) => {
                const isWinner = item.grade === result.predicted_grade;
                const pct = item.probability * 100;
                return (
                  <div
                    key={item.grade}
                    className={`rg-prob-item ${isWinner ? "is-predicted" : ""}`}
                  >
                    <div className="rg-prob-head">
                      <span>
                        {item.grade}: {item.label}
                      </span>
                      <span className="rg-mono">{pct.toFixed(1)}%</span>
                    </div>
                    <div className="rg-prob-track" aria-hidden="true">
                      <div
                        className={`rg-prob-fill ${isWinner ? "is-winner" : ""}`}
                        style={{ width: `${Math.max(1.5, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rg-card" aria-label="Clinical interpretation">
            <h3 className="rg-card-title">Clinical Interpretation</h3>

            <div className="rg-clinical-interp" style={{ marginTop: 14 }}>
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

            <p className="rg-clinical-note-foot">{SHORT_CLINICAL_DISCLAIMER}</p>
          </section>
        </div>
      </div>
    </div>
  );
}
