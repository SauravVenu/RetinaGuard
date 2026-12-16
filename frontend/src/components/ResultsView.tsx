"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Clock,
  FileText,
  Info,
  ScanEye,
} from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";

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
  const { currentScreening, setActiveSection } = useRetinaGuard();
  const [viewTab, setViewTab] = useState<InspectionTab>("side-by-side");

  if (!currentScreening) {
    return (
      <section className="rg-card">
        <div className="rg-empty-state">
          <p className="rg-empty-text">No screening results available.</p>
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            onClick={() => setActiveSection("upload")}
          >
            New Screening
          </button>
        </div>
      </section>
    );
  }

  const { result, originalImageDataUrl, referenceId, timestampIso, patient } = currentScreening;
  const hasGradcam = Boolean(result.explainability.gradcam_overlay_data_uri);
  const activeTab: InspectionTab =
    viewTab === "gradcam" && !hasGradcam ? "preprocessed" : viewTab;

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
            className="rg-btn rg-btn-secondary"
            onClick={() => setActiveSection("upload")}
          >
            <ScanEye size={15} aria-hidden="true" />
            <span>New Screening</span>
          </button>
          <button
            type="button"
            className="rg-btn rg-btn-primary"
            onClick={() => setActiveSection("report")}
          >
            <FileText size={15} aria-hidden="true" />
            <span>Generate Report</span>
            <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      </div>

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
                  <img src={originalImageDataUrl} alt="Original retinal fundus image" />
                </div>
                <figcaption>Original Image</figcaption>
              </figure>

              <figure className="rg-figure">
                <div className="rg-lightbox">
                  {hasGradcam ? (
                    <img
                      src={result.explainability.gradcam_overlay_data_uri!}
                      alt="Grad-CAM visual attribution overlay"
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

          <section className="rg-card" aria-label="Image quality assessment">
            <div className="rg-card-head">
              <h3 className="rg-card-title">Image Quality</h3>
              <span className="rg-quality-tag">
                {result.quality.passed
                  ? "Passed"
                  : `${result.quality.warnings.length} Warning(s)`}
              </span>
            </div>

            {result.quality.warnings.length > 0 ? (
              <ul className="rg-warning-cards">
                {result.quality.warnings.map((w) => (
                  <li key={w.code}>
                    <strong>{w.code}:</strong> {w.message}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="rg-muted-line">No image quality warnings detected.</p>
            )}

            <p className="rg-clinical-note-foot">
              Clinical decision-support output only. Does not replace professional ophthalmic
              judgement.
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
