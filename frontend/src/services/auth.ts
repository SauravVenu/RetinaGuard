/**
 * RetinaGuard FastAPI authentication client.
 *
 * All doctor authentication (login, registration, session restoration, and
 * logout) is backed by the FastAPI `/auth/*` endpoints using HttpOnly
 * SameSite=Lax session cookies with custom-header CSRF protection
 * (`X-Requested-With: RetinaGuard-Web`). Passwords and JWTs are never stored
 * in localStorage or sessionStorage.
 */

import { API_BASE_URL } from "@/services/api";

const DOCTOR_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{2,60}$/;
const HOSPITAL_CODE_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{1,31}$/;
const CSRF_HEADER_NAME = "X-Requested-With";
const CSRF_HEADER_VALUE = "RetinaGuard-Web";

export interface AuthenticatedDoctor {
  id: string;
  full_name: string;
  hospital_login_id: string;
  email: string | null;
  hospital_id: string;
  hospital_code: string;
  hospital_name: string;
  role: "doctor" | "hospital_admin";
  status: "pending" | "active" | "rejected" | "disabled";
  created_at: string;
}

export interface LoginPayload {
  doctorId: string;
  password: string;
}

export interface RegisterPayload {
  fullName: string;
  doctorId: string;
  hospitalCode: string;
  password: string;
  confirmPassword: string;
}

export interface AuthOutcome {
  ok: boolean;
  error?: string;
  message?: string;
  doctor?: AuthenticatedDoctor;
}

async function extractErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body?.detail) && body.detail.length > 0) {
      const firstMsg = body.detail[0]?.msg;
      if (typeof firstMsg === "string" && firstMsg.trim()) {
        return firstMsg;
      }
    }
  } catch {
    // Fall back to default message when response body is not JSON
  }
  return fallback;
}

export async function submitClinicalLogin(payload: LoginPayload): Promise<AuthOutcome> {
  const doctorId = payload.doctorId.trim().toUpperCase();
  if (!doctorId) {
    return { ok: false, error: "Enter your Doctor ID." };
  }
  if (!DOCTOR_ID_PATTERN.test(doctorId)) {
    return {
      ok: false,
      error: "Enter a valid Doctor ID (3-61 characters: letters, digits, '.', '_', or '-').",
    };
  }
  if (payload.password.length < 8) {
    return { ok: false, error: "Password must be at least 8 characters." };
  }

  try {
    const res = await fetch(`${API_BASE_URL}/auth/login`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
      },
      body: JSON.stringify({
        doctor_id: doctorId,
        password: payload.password,
      }),
    });

    if (!res.ok) {
      let fallback: string;
      if (res.status === 401) {
        fallback = "Invalid Doctor ID or password.";
      } else if (res.status === 429) {
        fallback = "Too many sign-in attempts. Please wait a minute and try again.";
      } else if (res.status >= 500) {
        fallback =
          "The authentication service is waking up or temporarily unavailable. Please wait a moment and try again.";
      } else {
        fallback = "Sign-in request could not be completed. Please try again.";
      }
      const detail = await extractErrorDetail(res, fallback);
      return { ok: false, error: detail };
    }

    const data = await res.json();
    if (!data?.doctor) {
      return { ok: false, error: "Authentication service returned an unexpected response." };
    }

    return {
      ok: true,
      doctor: data.doctor as AuthenticatedDoctor,
    };
  } catch {
    return {
      ok: false,
      error: "Unable to reach the hospital authentication service. Confirm the backend is running.",
    };
  }
}

export async function submitClinicalRegistration(
  payload: RegisterPayload
): Promise<AuthOutcome> {
  const fullName = payload.fullName.trim();
  const doctorId = payload.doctorId.trim().toUpperCase();
  const hospitalCode = payload.hospitalCode.trim().toUpperCase();

  if (fullName.length < 2) {
    return { ok: false, error: "Enter your full name." };
  }
  if (!doctorId || !DOCTOR_ID_PATTERN.test(doctorId)) {
    return {
      ok: false,
      error: "Enter a valid Doctor ID (3-61 characters: letters, digits, '.', '_', or '-').",
    };
  }
  if (!hospitalCode || !HOSPITAL_CODE_PATTERN.test(hospitalCode)) {
    return {
      ok: false,
      error: "Enter a valid Hospital Code (2-32 characters: letters, digits, '.', '_', or '-').",
    };
  }
  if (payload.password.length < 8) {
    return { ok: false, error: "Password must be at least 8 characters." };
  }
  if (payload.password !== payload.confirmPassword) {
    return { ok: false, error: "Passwords do not match." };
  }

  try {
    const res = await fetch(`${API_BASE_URL}/auth/register`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
      },
      body: JSON.stringify({
        full_name: fullName,
        doctor_id: doctorId,
        hospital_code: hospitalCode,
        password: payload.password,
      }),
    });

    if (!res.ok) {
      const detail = await extractErrorDetail(res, "Registration could not be completed.");
      return { ok: false, error: detail };
    }

    const data = await res.json();
    return {
      ok: true,
      message:
        typeof data?.message === "string" && data.message.trim()
          ? data.message
          : "Registration submitted. A hospital administrator must approve your account before you can sign in.",
      doctor: data?.doctor as AuthenticatedDoctor | undefined,
    };
  } catch {
    return {
      ok: false,
      error: "Unable to reach the hospital authentication service. Confirm the backend is running.",
    };
  }
}

export async function fetchAuthenticatedProfile(): Promise<AuthenticatedDoctor | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/auth/me`, {
      method: "GET",
      credentials: "include",
      cache: "no-store",
    });
    if (!res.ok) {
      return null;
    }
    const data = await res.json();
    if (!data || typeof data.id !== "string") {
      return null;
    }
    return data as AuthenticatedDoctor;
  } catch {
    return null;
  }
}

export async function submitClinicalLogout(): Promise<void> {
  try {
    await fetch(`${API_BASE_URL}/auth/logout`, {
      method: "POST",
      credentials: "include",
      headers: {
        [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
      },
    });
  } catch {
    // Always allow local session state to clear even if backend is unreachable
  }
}


export async function listHospitalDoctors(
  statusFilter?: "pending" | "active" | "rejected" | "disabled"
): Promise<AuthenticatedDoctor[]> {
  const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  const res = await fetch(`${API_BASE_URL}/auth/admin/doctors${qs}`, {
    method: "GET",
    credentials: "include",
    cache: "no-store",
  });
  if (!res.ok) {
    const detail = await extractErrorDetail(res, "Failed to load hospital doctor accounts.");
    throw new Error(detail);
  }
  return (await res.json()) as AuthenticatedDoctor[];
}

async function runDoctorAdminAction(
  doctorId: string,
  action: "approve" | "reject" | "disable"
): Promise<{ message: string; doctor: AuthenticatedDoctor }> {
  const res = await fetch(
    `${API_BASE_URL}/auth/admin/doctors/${encodeURIComponent(doctorId)}/${action}`,
    {
      method: "POST",
      credentials: "include",
      headers: {
        [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
      },
    }
  );
  if (!res.ok) {
    const detail = await extractErrorDetail(res, `Failed to ${action} doctor account.`);
    throw new Error(detail);
  }
  return (await res.json()) as { message: string; doctor: AuthenticatedDoctor };
}

export function approveDoctorAccount(doctorId: string) {
  return runDoctorAdminAction(doctorId, "approve");
}

export function rejectDoctorAccount(doctorId: string) {
  return runDoctorAdminAction(doctorId, "reject");
}

export function disableDoctorAccount(doctorId: string) {
  return runDoctorAdminAction(doctorId, "disable");
}
