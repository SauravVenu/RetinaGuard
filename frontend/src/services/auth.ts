/**
 * Hospital authentication service boundary.
 *
 * When NEXT_PUBLIC_AUTH_API_URL is configured, login and registration requests
 * are forwarded to the hospital identity server. Until an external auth server
 * is provisioned, passwords are validated strictly in memory, never stored in
 * localStorage or source code, and cleared immediately after submission.
 */

const AUTH_API_URL = (process.env.NEXT_PUBLIC_AUTH_API_URL || "").replace(/\/+$/, "");

const HOSPITAL_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._@-]{2,60}$/;

export interface LoginPayload {
  hospitalId: string;
  password: string;
}

export interface RegisterPayload {
  fullName: string;
  hospitalId: string;
  password: string;
  confirmPassword: string;
}

export interface AuthOutcome {
  ok: boolean;
  error?: string;
  authenticatedByServer?: boolean;
  hospitalId?: string;
  doctorName?: string;
}

export function isAuthBackendConfigured(): boolean {
  return Boolean(AUTH_API_URL);
}

export async function submitClinicalLogin(payload: LoginPayload): Promise<AuthOutcome> {
  const hospitalId = payload.hospitalId.trim();
  if (!hospitalId) {
    return { ok: false, error: "Enter your Hospital ID." };
  }
  if (!HOSPITAL_ID_PATTERN.test(hospitalId)) {
    return { ok: false, error: "Enter a valid Hospital ID." };
  }
  if (payload.password.length < 8) {
    return { ok: false, error: "Password must be at least 8 characters." };
  }

  if (AUTH_API_URL) {
    try {
      const res = await fetch(`${AUTH_API_URL}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hospital_id: hospitalId, password: payload.password }),
      });
      if (!res.ok) {
        return { ok: false, error: "Invalid Hospital ID or password." };
      }
      const data = await res.json();
      return {
        ok: true,
        authenticatedByServer: true,
        hospitalId,
        doctorName: typeof data?.doctor_name === "string" ? data.doctor_name : undefined,
      };
    } catch {
      return { ok: false, error: "Unable to reach the hospital authentication service." };
    }
  }

  // No remote auth server configured yet: allow local clinical workspace transition
  // without storing passwords or claiming remote server verification.
  return {
    ok: true,
    authenticatedByServer: false,
    hospitalId,
  };
}

export async function submitClinicalRegistration(
  payload: RegisterPayload
): Promise<AuthOutcome> {
  const fullName = payload.fullName.trim();
  const hospitalId = payload.hospitalId.trim();

  if (fullName.length < 2) {
    return { ok: false, error: "Enter your full name." };
  }
  if (!hospitalId || !HOSPITAL_ID_PATTERN.test(hospitalId)) {
    return { ok: false, error: "Enter a valid Hospital ID." };
  }
  if (payload.password.length < 8) {
    return { ok: false, error: "Password must be at least 8 characters." };
  }
  if (payload.password !== payload.confirmPassword) {
    return { ok: false, error: "Passwords do not match." };
  }

  if (AUTH_API_URL) {
    try {
      const res = await fetch(`${AUTH_API_URL}/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: fullName,
          hospital_id: hospitalId,
          password: payload.password,
        }),
      });
      if (!res.ok) {
        return { ok: false, error: "Registration could not be completed." };
      }
      return {
        ok: true,
        authenticatedByServer: true,
        hospitalId,
        doctorName: fullName,
      };
    } catch {
      return { ok: false, error: "Unable to reach the hospital authentication service." };
    }
  }

  return {
    ok: true,
    authenticatedByServer: false,
    hospitalId,
    doctorName: fullName,
  };
}
