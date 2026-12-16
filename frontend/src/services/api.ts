import type { HealthResponse, PredictionResponse } from "@/types/screening";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export const ALLOWED_IMAGE_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/webp",
  "image/bmp",
  "image/tiff",
]);

export const MAX_UPLOAD_BYTES = 15 * 1024 * 1024; // 15 MB (matches backend/main.py)

export class ApiError extends Error {
  status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function validateFundusFile(file: File): string | null {
  if (!file) {
    return "Select a retinal fundus image before continuing.";
  }
  const mime = (file.type || "").toLowerCase();
  if (mime === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
    return "PDF documents cannot be analyzed. Upload a retinal fundus photograph (PNG, JPEG, WebP, BMP, or TIFF).";
  }
  if (!ALLOWED_IMAGE_MIME_TYPES.has(mime)) {
    return `Unsupported file type (${mime || "unknown"}). Upload a PNG, JPEG, WebP, BMP, or TIFF retinal fundus image.`;
  }
  if (file.size === 0) {
    return "The selected file is empty. Choose a valid retinal fundus photograph.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File exceeds the ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB maximum upload limit.`;
  }
  return null;
}

export async function fetchBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal,
      cache: "no-store",
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      `Cannot reach the RetinaGuard backend at ${API_BASE_URL}. Confirm FastAPI is running.`,
      null
    );
  }

  if (!response.ok) {
    throw new ApiError(`Health check failed with HTTP ${response.status}.`, response.status);
  }

  const data = (await response.json()) as HealthResponse;
  if (!data || typeof data.status !== "string") {
    throw new ApiError("Backend returned an invalid health payload.", response.status);
  }
  return data;
}

export interface PredictOptions {
  includeGradcam?: boolean;
  targetClass?: number | null;
}

export async function submitFundusPrediction(
  file: File,
  options: PredictOptions = {}
): Promise<PredictionResponse> {
  const validationError = validateFundusFile(file);
  if (validationError) {
    throw new ApiError(validationError, 400);
  }

  const params = new URLSearchParams();
  params.set("include_gradcam", String(options.includeGradcam ?? true));
  if (typeof options.targetClass === "number") {
    params.set("target_class", String(options.targetClass));
  }

  const formData = new FormData();
  formData.append("file", file);

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/predict?${params.toString()}`, {
      method: "POST",
      credentials: "include",
      headers: {
        "X-Requested-With": "RetinaGuard-Web",
      },
      body: formData,
    });
  } catch {
    throw new ApiError(
      `Network error contacting ${API_BASE_URL}/predict. Verify the FastAPI server is running and CORS allows this origin.`,
      null
    );
  }

  if (!response.ok) {
    let detail = `Screening request failed (HTTP ${response.status}).`;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === "string" && errBody.detail.trim()) {
        detail = errBody.detail;
      }
    } catch {
      // Keep fallback detail when server returns non-JSON error
    }
    throw new ApiError(detail, response.status);
  }

  let payload: PredictionResponse;
  try {
    payload = (await response.json()) as PredictionResponse;
  } catch {
    throw new ApiError("Backend returned malformed JSON for prediction.", response.status);
  }

  if (
    typeof payload.predicted_grade !== "number" ||
    !Array.isArray(payload.probabilities) ||
    payload.probabilities.length !== 5
  ) {
    throw new ApiError(
      "Backend prediction response did not match the expected five-class schema.",
      response.status
    );
  }

  return payload;
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        resolve(reader.result);
      } else {
        reject(new Error("Could not encode image file for preview and reporting."));
      }
    };
    reader.onerror = () => reject(new Error("Failed to read image file."));
    reader.readAsDataURL(file);
  });
}
