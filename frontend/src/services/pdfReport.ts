"use client";

import { jsPDF } from "jspdf";
import {
  getClinicalInterpretation,
  SHORT_CLINICAL_DISCLAIMER,
} from "@/services/clinicalInterpretation";
import type { HospitalProfile, ScreeningRecord } from "@/types/screening";

export interface GeneratedPdfResult {
  filename: string;
  sizeBytes: number;
  blob: Blob;
}

function getNativeJsPdfFormat(dataUrl: string): "PNG" | "JPEG" | null {
  if (dataUrl.startsWith("data:image/png")) return "PNG";
  if (dataUrl.startsWith("data:image/jpeg") || dataUrl.startsWith("data:image/jpg")) {
    return "JPEG";
  }
  return null;
}

async function prepareImageForPdf(
  dataUrl: string
): Promise<{ dataUrl: string; format: "PNG" | "JPEG" }> {
  const nativeFmt = getNativeJsPdfFormat(dataUrl);
  if (nativeFmt) {
    return { dataUrl, format: nativeFmt };
  }

  if (typeof window === "undefined" || typeof document === "undefined") {
    throw new Error("Non-PNG/JPEG image conversion requires a browser environment.");
  }

  return new Promise((resolve, reject) => {
    const img = new window.Image();
    if (/^https?:\/\//i.test(dataUrl)) {
      img.crossOrigin = "anonymous";
    }
    img.onload = () => {
      try {
        const canvas = document.createElement("canvas");
        canvas.width = img.naturalWidth || 512;
        canvas.height = img.naturalHeight || 512;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          reject(new Error("Canvas 2D context unavailable for PDF image conversion."));
          return;
        }
        ctx.drawImage(img, 0, 0);
        resolve({ dataUrl: canvas.toDataURL("image/png"), format: "PNG" });
      } catch (err) {
        reject(err instanceof Error ? err : new Error("Failed to convert image for PDF."));
      }
    };
    img.onerror = () => reject(new Error("Failed to decode retinal image for PDF embedding."));
    img.src = dataUrl;
  });
}

function formatReadableDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatFilenameDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return new Date().toISOString().slice(0, 10);
  }
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function buildReportFilename(record: ScreeningRecord): string {
  const rawId = (record.patient.patientId || record.referenceId || "Patient").trim();
  const safeId = rawId.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "Patient";
  const datePart = formatFilenameDate(record.timestampIso);
  return `RetinaGuard_Report_${safeId}_${datePart}.pdf`;
}

export async function buildClinicalPdfReport(
  record: ScreeningRecord,
  profile: HospitalProfile
): Promise<GeneratedPdfResult> {
  const doc = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 14;
  const contentWidth = pageWidth - margin * 2;
  const bottomLimit = pageHeight - 14;

  const ensureSpace = (neededHeight: number, currentY: number): number => {
    if (currentY + neededHeight <= bottomLimit) {
      return currentY;
    }
    doc.addPage();
    return 18;
  };

  // Header band (charcoal)
  doc.setFillColor(17, 24, 39);
  doc.rect(0, 0, pageWidth, 28, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.text("RetinaGuard", margin, 12);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(226, 232, 240);
  doc.text("Clinical AI Decision Support — Diabetic Retinopathy Screening Report", margin, 18);
  doc.text(
    `${profile.hospitalName || "Hospital"} | ${profile.department || "Ophthalmology"}`,
    margin,
    23.5
  );

  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(9);
  doc.text(`Ref: ${record.referenceId}`, pageWidth - margin, 12, { align: "right" });
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.text(formatReadableDate(record.timestampIso), pageWidth - margin, 15, { align: "right" });
  if (record.clinicianReviewed) {
    const reviewerLabel = formatReviewerLabel(record);
    const reviewerIdLabel = formatReviewerDoctorId(record);
    if (!reviewerLabel || !reviewerIdLabel) {
      throw new Error(
        "Cannot generate a reviewed PDF until the reviewing doctor's name and Doctor ID are persisted."
      );
    }
    doc.text(reviewerLabel, pageWidth - margin, 20.5, { align: "right" });
    doc.text(reviewerIdLabel, pageWidth - margin, 25.5, { align: "right" });
  } else {
    doc.text("Draft — Not Reviewed", pageWidth - margin, 21.5, { align: "right" });
  }

  let y = 35;

  // Patient & clinician metadata row
  doc.setDrawColor(226, 232, 240);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(margin, y, contentWidth, 18, 2, 2, "FD");
  doc.setTextColor(17, 24, 39);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.text("Patient:", margin + 3, y + 6);
  doc.text("Patient ID / Eye:", margin + 3, y + 13);
  doc.setFont("helvetica", "normal");
  const ageSex = [record.patient.age ? `${record.patient.age}y` : null, record.patient.sex || null]
    .filter(Boolean)
    .join(", ");
  doc.text(
    `${record.patient.patientName || "Not specified"}${ageSex ? ` (${ageSex})` : ""}`,
    margin + 34,
    y + 6
  );
  doc.text(
    `${record.patient.patientId || "—"} | ${record.patient.eye}`,
    margin + 34,
    y + 13
  );

  doc.setFont("helvetica", "bold");
  doc.text("Clinician:", pageWidth / 2 + 6, y + 6);
  doc.text("Review Status:", pageWidth / 2 + 6, y + 13);
  doc.setFont("helvetica", "normal");
  doc.text(
    record.performedByDoctorName ||
      profile.doctorName ||
      record.performedByDoctorId ||
      profile.hospitalIdOrEmail ||
      "Not specified",
    pageWidth / 2 + 34,
    y + 6
  );
  doc.text(
    record.clinicianReviewed && record.clinicianReviewedAtIso
      ? `Reviewed (${formatReadableDate(record.clinicianReviewedAtIso)})`
      : "Pending clinician review",
    pageWidth / 2 + 34,
    y + 13
  );

  y += 23;

  // Predicted DR Grade box
  doc.setFillColor(241, 243, 245);
  doc.setDrawColor(100, 127, 140);
  doc.roundedRect(margin, y, contentWidth, 17, 2, 2, "FD");
  doc.setTextColor(100, 116, 139);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.2);
  doc.text("PREDICTED DR SEVERITY GRADE", margin + 4, y + 5.5);
  doc.setTextColor(17, 24, 39);
  doc.setFontSize(13);
  doc.text(
    `Grade ${record.result.predicted_grade} — ${record.result.predicted_label}`,
    margin + 4,
    y + 12.2
  );
  doc.setFontSize(11);
  doc.text(
    `${(record.result.confidence * 100).toFixed(1)}% confidence`,
    pageWidth - margin - 4,
    y + 12.2,
    { align: "right" }
  );

  y += 23;

  // Side-by-side Original Retinal Photograph, Grad-CAM & Five-Class Probabilities
  const imgBoxSize = 52;
  const gap = 7;
  const leftX = margin;
  const rightX = margin + imgBoxSize + gap;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.8);
  doc.setTextColor(17, 24, 39);
  doc.text("Original Retinal Photograph", leftX, y);
  doc.text(
    record.result.explainability.gradcam_overlay_data_uri
      ? "Grad-CAM Overlay"
      : "Retinal Image View",
    rightX,
    y
  );
  y += 3;

  doc.setFillColor(15, 23, 42);
  doc.rect(leftX, y, imgBoxSize, imgBoxSize, "F");
  doc.rect(rightX, y, imgBoxSize, imgBoxSize, "F");

  if (record.originalImageDataUrl) {
    const preparedOrig = await prepareImageForPdf(record.originalImageDataUrl);
    doc.addImage(
      preparedOrig.dataUrl,
      preparedOrig.format,
      leftX + 1,
      y + 1,
      imgBoxSize - 2,
      imgBoxSize - 2,
      undefined,
      "FAST"
    );
  }

  const secondaryImg =
    record.result.explainability.gradcam_overlay_data_uri ||
    record.result.explainability.preprocessed_image_data_uri;
  if (secondaryImg) {
    const preparedSecondary = await prepareImageForPdf(secondaryImg);
    doc.addImage(
      preparedSecondary.dataUrl,
      preparedSecondary.format,
      rightX + 1,
      y + 1,
      imgBoxSize - 2,
      imgBoxSize - 2,
      undefined,
      "FAST"
    );
  }

  // Right column beside images: Five-Class Probability bars
  const probX = rightX + imgBoxSize + 6;
  const probW = pageWidth - margin - probX;
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.8);
  doc.setTextColor(17, 24, 39);
  doc.text("Five-Class Probabilities", probX, y - 3);

  let py = y + 3;
  for (const item of record.result.probabilities) {
    const isPredicted = item.grade === record.result.predicted_grade;
    doc.setFont("helvetica", isPredicted ? "bold" : "normal");
    doc.setFontSize(8);
    doc.setTextColor(17, 24, 39);
    doc.text(`${item.grade}: ${item.label}`, probX, py);
    doc.text(`${(item.probability * 100).toFixed(1)}%`, pageWidth - margin, py, {
      align: "right",
    });

    doc.setFillColor(226, 232, 240);
    doc.roundedRect(probX, py + 1.5, probW, 3, 1, 1, "F");
    doc.setFillColor(isPredicted ? 17 : 148, isPredicted ? 24 : 163, isPredicted ? 39 : 184);
    doc.roundedRect(
      probX,
      py + 1.5,
      Math.max(1.2, probW * Math.min(1, Math.max(0, item.probability))),
      3,
      1,
      1,
      "F"
    );
    py += 10.2;
  }

  y += imgBoxSize + 8;

  // Clinical Interpretation (grade-specific, 4 subsections)
  const guide = getClinicalInterpretation(record.result.predicted_grade, {
    isUncertain: Boolean(record.result.uncertainty?.is_uncertain),
  });
  y = ensureSpace(16, y);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10.5);
  doc.setTextColor(17, 24, 39);
  doc.text("Clinical Interpretation", margin, y);
  y += 2;
  doc.setDrawColor(226, 232, 240);
  doc.line(margin, y, pageWidth - margin, y);
  y += 5;

  const subsections: Array<{ heading: string; body: string }> = [
    {
      heading: "A. Predicted Clinical Classification",
      body: `${guide.classificationTitle}. ${guide.predictedClassification}`,
    },
    {
      heading: "B. Medical Interpretation",
      body: guide.medicalInterpretation,
    },
    {
      heading: "C. Clinical Significance",
      body: guide.clinicalSignificance,
    },
    {
      heading: "D. Recommended Clinical Review",
      body: guide.recommendedClinicalReview,
    },
  ];

  for (const sub of subsections) {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.3);
    const wrappedBody = doc.splitTextToSize(sub.body, contentWidth);
    const blockHeight = 4.5 + wrappedBody.length * 3.7 + 3;
    y = ensureSpace(blockHeight, y);

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.6);
    doc.setTextColor(17, 24, 39);
    doc.text(sub.heading, margin, y);
    y += 4.2;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.3);
    doc.setTextColor(55, 65, 81);
    doc.text(wrappedBody, margin, y);
    y += wrappedBody.length * 3.7 + 3;
  }

  // Clinician Note
  const noteText = record.doctorNote.trim() || "No clinical note entered.";
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  const noteLines = doc.splitTextToSize(noteText, contentWidth - 6);
  const noteBoxHeight = Math.max(15, noteLines.length * 4 + 6);
  y = ensureSpace(noteBoxHeight + 10, y);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(9.5);
  doc.setTextColor(17, 24, 39);
  doc.text("Clinician Note", margin, y);
  y += 3;

  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(226, 232, 240);
  doc.roundedRect(margin, y, contentWidth, noteBoxHeight, 2, 2, "FD");
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.setTextColor(31, 41, 55);
  doc.text(noteLines, margin + 3, y + 5.5);
  y += noteBoxHeight + 6;

  // Short approved RetinaGuard disclaimer
  doc.setFont("helvetica", "normal");
  doc.setFontSize(7.8);
  const discLines = doc.splitTextToSize(SHORT_CLINICAL_DISCLAIMER, contentWidth - 6);
  const discHeight = discLines.length * 3.6 + 6;
  y = ensureSpace(discHeight + 4, y);

  doc.setFillColor(241, 243, 245);
  doc.setDrawColor(203, 213, 225);
  doc.roundedRect(margin, y, contentWidth, discHeight, 2, 2, "FD");
  doc.setTextColor(71, 85, 105);
  doc.text(discLines, margin + 3, y + 4.8);

  const blob = doc.output("blob");
  const filename = buildReportFilename(record);
  return {
    filename,
    sizeBytes: blob.size,
    blob,
  };
}

export function formatReviewerLabel(
  record: Pick<ScreeningRecord, "reviewedByDoctorName">
): string | null {
  const rawName = (record.reviewedByDoctorName || "").trim();
  if (!rawName) {
    return null;
  }
  const normalized = /^dr\.?\s+/i.test(rawName)
    ? rawName.replace(/^dr\.?\s+/i, "Dr. ")
    : `Dr. ${rawName}`;
  return `Reviewed by ${normalized}`;
}

export function formatReviewerDoctorId(
  record: Pick<ScreeningRecord, "reviewedByDoctorId">
): string | null {
  const rawId = (record.reviewedByDoctorId || "").trim();
  if (!rawId) {
    return null;
  }
  return `Doctor ID: ${rawId}`;
}

export function triggerClinicalPdfDownload(result: GeneratedPdfResult): void {
  if (typeof window === "undefined" || typeof document === "undefined") {
    throw new Error("PDF download is only available in the browser.");
  }
  const blobUrl = URL.createObjectURL(result.blob);
  const anchor = document.createElement("a");
  anchor.href = blobUrl;
  anchor.download = result.filename;
  anchor.rel = "noopener";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();

  window.setTimeout(() => {
    URL.revokeObjectURL(blobUrl);
  }, 15_000);
}

export async function generateAndDownloadClinicalPdf(
  record: ScreeningRecord,
  profile: HospitalProfile
): Promise<GeneratedPdfResult> {
  const result = await buildClinicalPdfReport(record, profile);
  triggerClinicalPdfDownload(result);
  return result;
}
