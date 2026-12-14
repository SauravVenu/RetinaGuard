"use client";

import React, { useEffect, useState } from "react";
import type { HealthResponse, PredictionResponse } from "@/types/screening";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

type ViewMode = "original" | "preprocessed" | "gradcam";

export default function RetinaGuardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("original");

  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/health`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as HealthResponse;
      })
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch(() => {
        if (active) {
          setHealth(null);
          setHealthError("Backend unreachable");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelected = (file: File | null) => {
    setErrorMsg(null);
    setResult(null);
    setViewMode("original");
    if (previewUrl) URL.revokeObjectURL(previewUrl);

    if (!file) {
      setSelectedFile(null);
      setPreviewUrl(null);
      return;
    }

    if (!file.type.startsWith("image/")) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setErrorMsg("Unsupported file type. Select a PNG, JPEG, WebP, BMP, or TIFF fundus image.");
      return;
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsLoading(true);
    setErrorMsg(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE}/predict?include_gradcam=true`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let detail = `Screening request failed (HTTP ${response.status}).`;
        try {
          const errBody = await response.json();
          if (typeof errBody?.detail === "string") detail = errBody.detail;
        } catch {
          // keep fallback detail
        }
        throw new Error(detail);
      }

      const payload = (await response.json()) as PredictionResponse;
      setResult(payload);
      setViewMode(payload.explainability.gradcam_overlay_data_uri ? "gradcam" : "preprocessed");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to reach RetinaGuard backend.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    handleFileSelected(null);
  };

  const activeImageSrc =
    viewMode === "gradcam" && result?.explainability.gradcam_overlay_data_uri
      ? result.explainability.gradcam_overlay_data_uri
      : viewMode === "preprocessed" && result?.explainability.preprocessed_image_data_uri
      ? result.explainability.preprocessed_image_data_uri
      : previewUrl;

  const statusDotClass = health
    ? health.trained_checkpoint_loaded
      ? "ok"
      : "demo"
    : "offline";

  const statusText = health
    ? health.trained_checkpoint_loaded
      ? `API ready (${health.model_architecture}, ${health.device})`
      : `API online (untrained demo fallback — load Colab checkpoint)`
    : healthError || "Checking backend...";

  return (
    <main className="rg-shell">
      <header className="rg-header">
        <div>
          <h1 className="rg-title">RetinaGuard</h1>
          <p className="rg-subtitle">
            Explainable five-class diabetic retinopathy severity grading with OpenCV quality checks
            and Grad-CAM visual attribution.
          </p>
        </div>
        <div className="rg-status-pill" aria-live="polite">
          <span className={`rg-dot ${statusDotClass}`} />
          <span>{statusText}</span>
        </div>
      </header>

      <aside className="rg-disclaimer" role="note">
        <strong>Research Prototype Notice:</strong>{" "}
        {result?.disclaimer ||
          health?.disclaimer ||
          "RetinaGuard is an educational and research screening prototype only. It is NOT a clinically validated diagnostic system and must not be used for medical diagnosis or patient care."}
      </aside>

      <div className="rg-grid">
        <section className="rg-panel" aria-label="Fundus image upload and viewer">
          <h2>Retinal Fundus Image</h2>

          <label className="rg-dropzone" htmlFor="fundus-file-input">
            <input
              id="fundus-file-input"
              className="rg-file-input"
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
              onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
            />
            <div>
              <strong>{selectedFile ? selectedFile.name : "Choose a retinal fundus image"}</strong>
              <p style={{ margin: "6px 0 0", fontSize: "0.86rem", color: "#4b5e70" }}>
                PNG, JPEG, WebP, BMP, or TIFF up to 15 MB
              </p>
            </div>
          </label>

          <div className="rg-actions">
            <button
              type="button"
              className="rg-btn rg-btn-primary"
              disabled={!selectedFile || isLoading}
              onClick={handleAnalyze}
            >
              {isLoading ? "Analyzing fundus image..." : "Analyze fundus image"}
            </button>
            {selectedFile && (
              <button
                type="button"
                className="rg-btn rg-btn-secondary"
                disabled={isLoading}
                onClick={handleReset}
              >
                Clear
              </button>
            )}
          </div>

          {errorMsg && (
            <div className="rg-error" role="alert">
              {errorMsg}
            </div>
          )}

          {activeImageSrc && (
            <>
              <div className="rg-viewer-tabs" role="tablist" aria-label="Image inspection mode">
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewMode === "original"}
                  className={`rg-tab ${viewMode === "original" ? "active" : ""}`}
                  onClick={() => setViewMode("original")}
                >
                  Original
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewMode === "preprocessed"}
                  disabled={!result}
                  className={`rg-tab ${viewMode === "preprocessed" ? "active" : ""}`}
                  onClick={() => setViewMode("preprocessed")}
                >
                  Preprocessed (224x224)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewMode === "gradcam"}
                  disabled={!result?.explainability.gradcam_overlay_data_uri}
                  className={`rg-tab ${viewMode === "gradcam" ? "active" : ""}`}
                  onClick={() => setViewMode("gradcam")}
                >
                  Grad-CAM Overlay
                </button>
              </div>

              <div className="rg-image-frame">
                <img
                  src={activeImageSrc}
                  alt={
                    viewMode === "gradcam"
                      ? "Grad-CAM heatmap overlay on preprocessed fundus image"
                      : viewMode === "preprocessed"
                      ? "Preprocessed 224x224 retinal fundus image"
                      : "Uploaded retinal fundus preview"
                  }
                />
              </div>
            </>
          )}
        </section>

        <section className="rg-panel" aria-label="Screening prediction report">
          <h2>Screening Output</h2>

          {!result ? (
            <p className="rg-empty">
              Upload a retinal fundus photograph and select <strong>Analyze fundus image</strong> to
              inspect non-blocking image quality checks, predicted ICDR severity grade (0–4),
              five-class probabilities, uncertainty warnings, and the Grad-CAM overlay.
            </p>
          ) : (
            <>
              <div className={`rg-grade-banner grade-${result.predicted_grade}`}>
                <div>
                  <div style={{ fontSize: "0.84rem", color: "#4b5e70" }}>Predicted ICDR Grade</div>
                  <p className="rg-grade-title">
                    Grade {result.predicted_grade}: {result.predicted_label}
                  </p>
                </div>
                <div className="rg-confidence">
                  {(result.confidence * 100).toFixed(1)}% confidence
                </div>
              </div>

              <p className="rg-interpretation">{result.interpretation}</p>

              {!result.model_info.trained_checkpoint_loaded && (
                <div className="rg-alert-box" role="status">
                  <strong>Demo Fallback Weights Active:</strong> No trained Colab checkpoint is
                  loaded yet. Predictions below are from untrained weights for UI/API verification
                  only.
                </div>
              )}

              {result.uncertainty.is_uncertain && (
                <div className="rg-alert-box" role="status">
                  <strong>Uncertainty Warning:</strong> Interpret this prediction with extra
                  caution.
                  <ul>
                    {result.uncertainty.reasons.map((reason, idx) => (
                      <li key={idx}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}

              {result.quality.warnings.length > 0 && (
                <div className="rg-alert-box" role="status">
                  <strong>Image Quality Warnings (non-blocking):</strong>
                  <ul>
                    {result.quality.warnings.map((w) => (
                      <li key={w.code}>
                        <strong>{w.code}:</strong> {w.message} (measured {w.value}, threshold{" "}
                        {w.threshold})
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <h3 style={{ margin: "20px 0 6px", fontSize: "0.96rem" }}>
                Five-Class Probability Distribution
              </h3>
              <div className="rg-prob-list">
                {result.probabilities.map((item) => (
                  <div className="rg-prob-row" key={item.grade}>
                    <span>
                      {item.grade}: {item.label}
                    </span>
                    <div className="rg-prob-track" aria-hidden="true">
                      <div
                        className="rg-prob-fill"
                        style={{ width: `${Math.max(1, item.probability * 100)}%` }}
                      />
                    </div>
                    <span className="rg-prob-pct">{(item.probability * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>

              <div className="rg-metrics-row" aria-label="Image quality metrics">
                <span className="rg-metric-chip">
                  Quality check: {result.quality.passed ? "Pass" : "Warnings"}
                </span>
                <span className="rg-metric-chip">
                  Entropy: {result.uncertainty.entropy.toFixed(2)} /{" "}
                  {result.uncertainty.max_entropy.toFixed(2)}
                </span>
                {typeof result.quality.metrics.laplacian_variance === "number" && (
                  <span className="rg-metric-chip">
                    Sharpness: {result.quality.metrics.laplacian_variance.toFixed(1)}
                  </span>
                )}
                {typeof result.quality.metrics.fov_area_ratio === "number" && (
                  <span className="rg-metric-chip">
                    FOV: {(result.quality.metrics.fov_area_ratio * 100).toFixed(0)}%
                  </span>
                )}
              </div>

              <p className="rg-limitation">
                <strong>Explainability Note ({result.explainability.method}):</strong>{" "}
                {result.explainability.limitation_note}
              </p>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
