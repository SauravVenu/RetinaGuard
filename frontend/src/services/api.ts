import type {
  BackendPatient,
  BackendScreeningRecord,
  HealthResponse,
  PredictionResponse,
  SignedArtifactUrlResponse,
} from "@/types/screening";

const CSRF_HEADER_NAME = "X-Requested-With";
const CSRF_HEADER_VALUE = "RetinaGuard-Web";

export const PROXY_API_BASE_URL = "/api/backend";
export const DEV_DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

/**
 * Resolve the browser-facing API base URL:
 * - Production always uses the relative same-origin Next.js proxy (`/api/backend`)
 *   so HttpOnly SameSite=Lax cookies work without exposing any backend hostname.
 * - Local development uses `NEXT_PUBLIC_API_URL` if set, or `http://127.0.0.1:8000`.
 */
export function resolveApiBaseUrl(options?: {
  nodeEnv?: string;
  publicApiUrl?: string;
}): string {
  const env = options?.nodeEnv ?? process.env.NODE_ENV;
  if (env === "production") {
    return PROXY_API_BASE_URL;
  }
  const devUrl = (
    options?.publicApiUrl ??
    process.env.NEXT_PUBLIC_API_URL ??
    DEV_DEFAULT_API_BASE_URL
  ).trim();
  return (devUrl || DEV_DEFAULT_API_BASE_URL).replace(/\/+$/, "");
}

export const API_BASE_URL = resolveApiBaseUrl();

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
      credentials: "include",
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
  patientId?: string | null;
  eye?: string;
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
  if (options.patientId) {
    params.set("patient_id", options.patientId);
  }
  if (options.eye) {
    params.set("eye", options.eye);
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


async function extractApiError(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body?.detail) && body.detail.length > 0 && typeof body.detail[0]?.msg === "string") {
      return body.detail[0].msg;
    }
  } catch {
    // Fallback to generic message
  }
  return fallback;
}

async function authedJsonRequest<T>(
  path: string,
  init: RequestInit = {},
  fallbackError = "Request failed."
): Promise<T> {
  let response: Response;
  try {
    const headers: Record<string, string> = {
      [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
      ...(init.headers as Record<string, string> | undefined),
    };
    if (init.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      credentials: "include",
      headers,
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      `Cannot reach the RetinaGuard backend at ${API_BASE_URL}. Confirm FastAPI is running.`,
      null
    );
  }

  if (!response.ok) {
    const detail = await extractApiError(response, `${fallbackError} (HTTP ${response.status}).`);
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export interface PatientCreateInput {
  hospital_patient_id: string;
  full_name: string;
  age?: number | null;
  sex?: string | null;
}

export interface PatientUpdateInput {
  hospital_patient_id?: string;
  full_name?: string;
  age?: number | null;
  sex?: string | null;
}

export async function createPatient(payload: PatientCreateInput): Promise<BackendPatient> {
  return authedJsonRequest<BackendPatient>(
    "/patients",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    "Failed to register patient"
  );
}

export async function lookupPatientByHospitalId(
  hospitalPatientId: string
): Promise<BackendPatient | null> {
  const cleaned = hospitalPatientId.trim();
  if (!cleaned) return null;
  const params = new URLSearchParams();
  params.set("hospital_patient_id", cleaned);
  try {
    return await authedJsonRequest<BackendPatient>(
      `/patients/lookup?${params.toString()}`,
      { method: "GET" },
      "Failed to look up patient by Hospital ID"
    );
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null;
    }
    throw err;
  }
}

export async function listMyScreenings(): Promise<BackendScreeningRecord[]> {
  return authedJsonRequest<BackendScreeningRecord[]>(
    "/screenings/mine",
    { method: "GET" },
    "Failed to load your screening history"
  );
}

export async function listPatientScreenings(
  patientId: string
): Promise<BackendScreeningRecord[]> {
  return authedJsonRequest<BackendScreeningRecord[]>(
    `/patients/${encodeURIComponent(patientId)}/screenings`,
    { method: "GET" },
    "Failed to load patient screening history"
  );
}

export async function findPatientByExactMrn(mrn: string): Promise<BackendPatient | null> {
  return lookupPatientByHospitalId(mrn);
}

export async function getPatient(patientId: string): Promise<BackendPatient> {
  return authedJsonRequest<BackendPatient>(
    `/patients/${encodeURIComponent(patientId)}`,
    { method: "GET" },
    "Failed to retrieve patient"
  );
}

export async function updatePatient(
  patientId: string,
  payload: PatientUpdateInput
): Promise<BackendPatient> {
  return authedJsonRequest<BackendPatient>(
    `/patients/${encodeURIComponent(patientId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    },
    "Failed to update patient"
  );
}

export async function listScreenings(params: {
  patientId: string;
  q?: string;
}): Promise<BackendScreeningRecord[]> {
  const qs = new URLSearchParams();
  qs.set("patient_id", params.patientId);
  if (params.q && params.q.trim()) qs.set("q", params.q.trim());
  return authedJsonRequest<BackendScreeningRecord[]>(
    `/screenings?${qs.toString()}`,
    { method: "GET" },
    "Failed to load screening history"
  );
}

export async function getScreening(screeningId: string): Promise<BackendScreeningRecord> {
  return authedJsonRequest<BackendScreeningRecord>(
    `/screenings/${encodeURIComponent(screeningId)}`,
    { method: "GET" },
    "Failed to retrieve screening record"
  );
}

export async function updateScreening(
  screeningId: string,
  payload: {
    doctor_note?: string;
    clinician_reviewed?: boolean;
    status?: string;
  }
): Promise<BackendScreeningRecord> {
  return authedJsonRequest<BackendScreeningRecord>(
    `/screenings/${encodeURIComponent(screeningId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    },
    "Failed to update screening record"
  );
}


export async function uploadScreeningReportPdf(
  screeningId: string,
  pdfBlob: Blob,
  filename: string
): Promise<BackendScreeningRecord> {
  const formData = new FormData();
  formData.append("file", pdfBlob, filename);

  let response: Response;
  try {
    response = await fetch(
      `${API_BASE_URL}/screenings/${encodeURIComponent(screeningId)}/report`,
      {
        method: "POST",
        credentials: "include",
        headers: {
          [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
        },
        body: formData,
      }
    );
  } catch {
    throw new ApiError(
      `Cannot reach the RetinaGuard backend at ${API_BASE_URL} to archive PDF report.`,
      null
    );
  }

  if (!response.ok) {
    const detail = await extractApiError(
      response,
      `Failed to archive PDF report (HTTP ${response.status}).`
    );
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as BackendScreeningRecord;
}

export async function fetchScreeningArtifactSignedUrl(
  screeningId: string,
  artifactKind: "original" | "gradcam" | "report"
): Promise<SignedArtifactUrlResponse> {
  return authedJsonRequest<SignedArtifactUrlResponse>(
    `/screenings/${encodeURIComponent(screeningId)}/artifacts/${artifactKind}`,
    { method: "GET" },
    `Failed to fetch signed URL for ${artifactKind} artifact`
  );
}
