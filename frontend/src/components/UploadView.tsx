"use client";

import React, { useRef, useState } from "react";
import {
  ArrowLeft,
  Eye,
  FileWarning,
  Loader2,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { useRetinaGuard } from "@/context/RetinaGuardContext";
import { hasValidPersistedPatient } from "@/utils/patientValidation";
import {
  fileToDataUrl,
  MAX_UPLOAD_BYTES,
  submitFundusPrediction,
  validateFundusFile,
} from "@/services/api";

export function hasValidSavedPatientContext(draftPatient: {
  patientRecordId?: string | null;
  patientName?: string | null;
  patientId?: string | null;
  age?: string | number | null;
  sex?: string | null;
  eye?: string | null;
}): boolean {
  return hasValidPersistedPatient(draftPatient);
}

export function UploadView() {
  const {
    setActiveSection,
    setDashboardTab,
    draftPatient,
    recordNewScreening,
  } = useRetinaGuard();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewDataUrl, setPreviewDataUrl] = useState<string | null>(null);
  const [imageDimensions, setImageDimensions] = useState<{ w: number; h: number } | null>(null);
  const [includeGradcam, setIncludeGradcam] = useState<boolean>(true);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleFileSelection = async (file: File | null) => {
    setErrorMsg(null);
    setImageDimensions(null);

    if (!file) {
      setSelectedFile(null);
      setPreviewDataUrl(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    const validationError = validateFundusFile(file);
    if (validationError) {
      setSelectedFile(null);
      setPreviewDataUrl(null);
      setErrorMsg(validationError);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    try {
      const dataUrl = await fileToDataUrl(file);
      setSelectedFile(file);
      setPreviewDataUrl(dataUrl);
    } catch (err) {
      setSelectedFile(null);
      setPreviewDataUrl(null);
      setErrorMsg(err instanceof Error ? err.message : "Could not read selected image file.");
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0] ?? null;
    void handleFileSelection(dropped);
  };

  const handleAnalyze = async () => {
    if (!hasValidSavedPatientContext(draftPatient) || !selectedFile || !previewDataUrl) return;
    setIsSubmitting(true);
    setErrorMsg(null);

    try {
      const prediction = await submitFundusPrediction(selectedFile, {
        includeGradcam,
        patientId: draftPatient.patientRecordId ?? null,
        eye: draftPatient.eye,
      });
      recordNewScreening({
        fileName: selectedFile.name,
        fileSizeBytes: selectedFile.size,
        originalImageDataUrl: previewDataUrl,
        result: prediction,
      });
      setActiveSection("results");
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unable to complete screening analysis. Please try again."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const hasPatient = hasValidSavedPatientContext(draftPatient);

  if (!hasPatient) {
    return (
      <div className="rg-stack">
        <section className="rg-card" aria-label="Patient details required">
          <h2 className="rg-card-title">Patient Details Required</h2>
          <p className="rg-card-desc">
            Please enter or look up patient details on the Dashboard before uploading a retinal
            fundus photograph.
          </p>
          <div style={{ marginTop: "16px" }}>
            <button
              type="button"
              className="rg-btn rg-btn-primary"
              onClick={() => {
                setDashboardTab("overview");
                setActiveSection("dashboard");
              }}
            >
              <ArrowLeft size={16} aria-hidden="true" />
              <span>Go to Dashboard</span>
            </button>
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="rg-stack">
      <div className="rg-section-toolbar">
        <div className="rg-patient-strip">
          <span>
            <strong>Patient:</strong> {draftPatient.patientName || "—"}
          </span>
          <span>
            <strong>ID:</strong> <span className="rg-mono">{draftPatient.patientId || "—"}</span>
          </span>
          {draftPatient.age && (
            <span>
              <strong>Age:</strong> {draftPatient.age}
            </span>
          )}
          <span>
            <strong>Eye:</strong> {draftPatient.eye}
          </span>
        </div>
      </div>

      <div className="rg-upload-grid">
        <section className="rg-card" aria-label="Retinal fundus image upload">
          <h2 className="rg-card-title">Upload Retinal Fundus Image</h2>
          <p className="rg-card-desc">
            Select a color retinal fundus photograph (PNG, JPEG, WebP, BMP, or TIFF).
          </p>

          <div
            className={`rg-dropzone ${isDragging ? "is-dragging" : ""} ${
              selectedFile ? "has-file" : ""
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              id="fundus-upload-input"
              type="file"
              className="rg-sr-only"
              accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
              onChange={(e) => void handleFileSelection(e.target.files?.[0] ?? null)}
              disabled={isSubmitting}
            />

            <div className="rg-dropzone-icon">
              <UploadCloud size={30} aria-hidden="true" />
            </div>

            <p className="rg-dropzone-heading">
              {selectedFile
                ? selectedFile.name
                : "Drag and drop a retinal fundus photograph here"}
            </p>
            <p className="rg-dropzone-sub">
              Maximum file size {MAX_UPLOAD_BYTES / (1024 * 1024)} MB
            </p>

            <div className="rg-dropzone-actions">
              <button
                type="button"
                className="rg-btn rg-btn-secondary"
                disabled={isSubmitting}
                onClick={() => fileInputRef.current?.click()}
              >
                {selectedFile ? (
                  <>
                    <RefreshCw size={15} aria-hidden="true" />
                    <span>Replace Image</span>
                  </>
                ) : (
                  <span>Browse Files</span>
                )}
              </button>

              {selectedFile && (
                <button
                  type="button"
                  className="rg-btn rg-btn-secondary"
                  disabled={isSubmitting}
                  onClick={() => void handleFileSelection(null)}
                >
                  <Trash2 size={15} aria-hidden="true" />
                  <span>Remove</span>
                </button>
              )}
            </div>
          </div>

          <label className="rg-checkbox-row">
            <input
              type="checkbox"
              checked={includeGradcam}
              onChange={(e) => setIncludeGradcam(e.target.checked)}
              disabled={isSubmitting}
            />
            <span>Include Grad-CAM attention overlay</span>
          </label>

          {errorMsg && (
            <div className="rg-inline-alert is-error" role="alert">
              <FileWarning size={16} aria-hidden="true" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className="rg-submit-row">
            <button
              type="button"
              className="rg-btn rg-btn-primary rg-btn-lg"
              disabled={!selectedFile || isSubmitting}
              onClick={() => void handleAnalyze()}
            >
              {isSubmitting ? (
                <>
                  <Loader2 size={17} className="rg-spin" aria-hidden="true" />
                  <span>Analyzing Image...</span>
                </>
              ) : (
                <>
                  <Eye size={17} aria-hidden="true" />
                  <span>Analyze Retinal Image</span>
                </>
              )}
            </button>
          </div>
        </section>

        <section className="rg-card" aria-label="Selected retinal image preview">
          <h2 className="rg-card-title">Image Preview</h2>

          <div className="rg-lightbox">
            {previewDataUrl ? (
              <img
                src={previewDataUrl}
                alt="Selected retinal fundus photograph preview"
                onLoad={(e) => {
                  const target = e.currentTarget;
                  setImageDimensions({ w: target.naturalWidth, h: target.naturalHeight });
                }}
              />
            ) : (
              <div className="rg-lightbox-empty">
                <Eye size={30} aria-hidden="true" />
                <p>No image selected</p>
              </div>
            )}
          </div>

          {selectedFile && (
            <dl className="rg-file-meta">
              <div>
                <dt>File</dt>
                <dd>{selectedFile.name}</dd>
              </div>
              <div>
                <dt>Size</dt>
                <dd className="rg-mono">{(selectedFile.size / 1024).toFixed(1)} KB</dd>
              </div>
              <div>
                <dt>Resolution</dt>
                <dd className="rg-mono">
                  {imageDimensions ? `${imageDimensions.w} × ${imageDimensions.h} px` : "—"}
                </dd>
              </div>
            </dl>
          )}
        </section>
      </div>
    </div>
  );
}
