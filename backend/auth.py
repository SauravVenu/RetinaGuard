"""Phase 9: Argon2id password hashing, JWT tokens, HttpOnly cookie/CSRF handling, and RBAC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import re
import secrets
from typing import Any, Literal, Optional
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response, status
import jwt
from jwt import ExpiredSignatureError, InvalidTokenError
from sqlalchemy.orm import Session

from backend.db import get_db
from backend.models import Doctor, RevokedToken

AUTH_COOKIE_NAME = "rg_access_token"
CSRF_HEADER_NAME = "x-requested-with"
CSRF_HEADER_EXPECTED = "RetinaGuard-Web"
JWT_ALGORITHM = "HS256"
MIN_JWT_SECRET_LENGTH = 32
VALID_APP_ENVS = frozenset({"production", "development", "test"})
VALID_COOKIE_SAMESITE = frozenset({"lax", "none"})
PLACEHOLDER_JWT_SECRETS = frozenset(
    {
        "replace-with-strong-random-secret",
        "changeme",
        "secret",
        "dev-secret",
        "test-secret",
    }
)

_PASSWORD_HASHER = PasswordHasher()
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
DOCTOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,60}$")
HOSPITAL_CODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,31}$")


def normalize_and_validate_doctor_id(raw: str) -> str:
    """Trim, validate, and normalize a Doctor ID to canonical uppercase."""
    cleaned = (raw or "").strip()
    if not cleaned or not DOCTOR_ID_PATTERN.match(cleaned):
        raise ValueError(
            "Enter a valid Doctor ID (3-61 characters: letters, digits, '.', '_', or '-')."
        )
    return cleaned.upper()


def normalize_and_validate_hospital_code(raw: str) -> str:
    """Trim, validate, and normalize a Hospital Code to canonical uppercase."""
    cleaned = (raw or "").strip()
    if not cleaned or not HOSPITAL_CODE_PATTERN.match(cleaned):
        raise ValueError(
            "Enter a valid Hospital Code (2-32 characters: letters, digits, '.', '_', or '-')."
        )
    return cleaned.upper()


def get_app_env(explicit: Optional[str] = None) -> str:
    """Resolve runtime environment; defaults to 'production' (fail-closed)."""
    raw = (explicit if explicit is not None else os.environ.get("RETINAGUARD_ENV", "production")).strip().lower()
    if not raw:
        raw = "production"
    if raw not in VALID_APP_ENVS:
        raise RuntimeError(
            f"Invalid RETINAGUARD_ENV='{raw}'. Must be one of: {', '.join(sorted(VALID_APP_ENVS))}."
        )
    return raw


def parse_bool_env(name: str, *, default: bool) -> bool:
    """Strictly parse a boolean environment variable; reject invalid values safely."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise RuntimeError(
        f"Invalid boolean value for {name}='{raw}'. Expected 'true' or 'false'."
    )


def _is_strong_jwt_secret(secret: str) -> bool:
    cleaned = secret.strip()
    if len(cleaned) < MIN_JWT_SECRET_LENGTH:
        return False
    if cleaned.lower() in PLACEHOLDER_JWT_SECRETS:
        return False
    return True


def validate_runtime_security_config(
    *,
    env: str,
    require_auth: bool,
    jwt_secret: Optional[str],
    cookie_secure: bool,
    cors_origins: list[str],
    cookie_samesite: str = "lax",
) -> str:
    """Enforce fail-closed security invariants before the backend serves traffic."""
    if any(origin.strip() == "*" for origin in cors_origins):
        raise RuntimeError(
            "Wildcard '*' in RETINAGUARD_CORS_ORIGINS is prohibited when credentials are enabled."
        )

    normalized_samesite = get_cookie_samesite(cookie_samesite)
    if normalized_samesite == "none" and not cookie_secure:
        raise RuntimeError(
            "RETINAGUARD_COOKIE_SAMESITE=none requires Secure cookies (RETINAGUARD_COOKIE_SECURE=true)."
        )

    candidate_secret = (
        jwt_secret.strip()
        if isinstance(jwt_secret, str) and jwt_secret.strip()
        else os.environ.get("RETINAGUARD_JWT_SECRET", "").strip()
    )

    if env == "production":
        if not require_auth:
            raise RuntimeError(
                "RETINAGUARD_REQUIRE_AUTH=false is prohibited in production. "
                "Set RETINAGUARD_ENV=development or test explicitly for local unauthenticated testing."
            )
        if not cookie_secure:
            raise RuntimeError(
                "RETINAGUARD_COOKIE_SECURE=false is prohibited in production (HTTPS Secure cookies required)."
            )
        if not candidate_secret or not _is_strong_jwt_secret(candidate_secret):
            raise RuntimeError(
                f"RETINAGUARD_JWT_SECRET must be set to a strong non-placeholder value "
                f"(at least {MIN_JWT_SECRET_LENGTH} characters) in production."
            )
        return candidate_secret

    if candidate_secret:
        if not _is_strong_jwt_secret(candidate_secret):
            raise RuntimeError(
                f"Configured RETINAGUARD_JWT_SECRET is weak or a placeholder "
                f"(minimum {MIN_JWT_SECRET_LENGTH} characters required)."
            )
        return candidate_secret

    return _EPHEMERAL_DEV_SECRET


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, plain_password))
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def get_jwt_secret(request: Optional[Request] = None) -> str:
    """Resolve validated JWT signing secret from app state or environment."""
    if request is not None:
        app_secret = getattr(request.app.state, "jwt_secret", None)
        if isinstance(app_secret, str) and app_secret:
            return app_secret
    env = get_app_env()
    env_secret = os.environ.get("RETINAGUARD_JWT_SECRET", "").strip()
    if env_secret and _is_strong_jwt_secret(env_secret):
        return env_secret
    if env == "production":
        raise RuntimeError(
            f"RETINAGUARD_JWT_SECRET must be set (minimum {MIN_JWT_SECRET_LENGTH} characters) in production."
        )
    return _EPHEMERAL_DEV_SECRET


def get_jwt_expire_minutes() -> int:
    raw = os.environ.get("RETINAGUARD_JWT_EXPIRE_MINUTES", "30").strip()
    try:
        minutes = int(raw)
        return max(1, min(minutes, 1440))
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid integer for RETINAGUARD_JWT_EXPIRE_MINUTES='{raw}'."
        ) from exc


def is_cookie_secure(env: Optional[str] = None) -> bool:
    """Default Secure=True in production, Secure=False only in development/test unless set."""
    resolved_env = get_app_env(env)
    return parse_bool_env("RETINAGUARD_COOKIE_SECURE", default=(resolved_env == "production"))


def get_cookie_samesite(explicit: Optional[str] = None) -> Literal["lax", "none"]:
    """Resolve and validate cookie SameSite policy ('lax' default, or 'none' with Secure)."""
    raw = (
        explicit
        if explicit is not None
        else os.environ.get("RETINAGUARD_COOKIE_SAMESITE", "lax")
    ).strip().lower()
    if not raw:
        raw = "lax"
    if raw not in VALID_COOKIE_SAMESITE:
        raise RuntimeError(
            f"Invalid RETINAGUARD_COOKIE_SAMESITE='{raw}'. Must be one of: lax, none."
        )
    return "none" if raw == "none" else "lax"


def create_access_token(
    *,
    doctor: Doctor,
    secret: str,
    expires_delta: Optional[timedelta] = None,
) -> tuple[str, dict[str, Any]]:
    """Create a short-lived signed JWT embedding doctor ID, hospital ID, role, and unique jti."""
    now = datetime.now(timezone.utc)
    delta = expires_delta if expires_delta is not None else timedelta(minutes=get_jwt_expire_minutes())
    exp = now + delta
    jti = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "sub": doctor.id,
        "hospital_id": doctor.hospital_id,
        "role": doctor.role,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm=JWT_ALGORITHM)
    return token, payload


def decode_access_token(token: str, *, secret: str) -> dict[str, Any]:
    """Decode and verify a JWT access token; raises HTTP 401 on invalid or expired tokens."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "hospital_id", "role", "jti", "exp"]},
        )
        return dict(payload)
    except ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def set_auth_cookie(
    response: Response,
    token: str,
    max_age_seconds: int,
    *,
    secure: Optional[bool] = None,
    samesite: Optional[str] = None,
) -> None:
    """Attach the JWT in an HttpOnly cookie with validated SameSite ('lax' or 'none')."""
    cookie_secure = is_cookie_secure() if secure is None else secure
    cookie_samesite = get_cookie_samesite(samesite)
    if cookie_samesite == "none" and not cookie_secure:
        raise RuntimeError(
            "RETINAGUARD_COOKIE_SAMESITE=none requires Secure cookies (RETINAGUARD_COOKIE_SECURE=true)."
        )
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=cookie_secure,
        samesite=cookie_samesite,
        max_age=max_age_seconds,
        path="/",
    )


def clear_auth_cookie(
    response: Response,
    *,
    secure: Optional[bool] = None,
    samesite: Optional[str] = None,
) -> None:
    """Clear the HttpOnly session cookie on logout."""
    cookie_secure = is_cookie_secure() if secure is None else secure
    cookie_samesite = get_cookie_samesite(samesite)
    if cookie_samesite == "none" and not cookie_secure:
        raise RuntimeError(
            "RETINAGUARD_COOKIE_SAMESITE=none requires Secure cookies (RETINAGUARD_COOKIE_SECURE=true)."
        )
    response.delete_cookie(
        key=AUTH_COOKIE_NAME,
        httponly=True,
        secure=cookie_secure,
        samesite=cookie_samesite,
        path="/",
    )


def extract_token_and_source(request: Request) -> tuple[Optional[str], Optional[str]]:
    """Extract JWT from Authorization Bearer header or HttpOnly cookie."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token, "bearer"
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip(), "cookie"
    return None, None


def enforce_cookie_csrf(request: Request, source: Optional[str]) -> None:
    """Require custom header on cookie-authenticated state-changing requests to mitigate CSRF."""
    if source == "cookie" and request.method.upper() not in ("GET", "HEAD", "OPTIONS"):
        header_val = request.headers.get(CSRF_HEADER_NAME, "").strip()
        if header_val != CSRF_HEADER_EXPECTED:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing or invalid CSRF protection header.",
            )


def revoke_token_payload(db: Session, payload: dict[str, Any]) -> None:
    """Record a token's jti in revoked_tokens so it can no longer be used."""
    jti = str(payload.get("jti", ""))
    doctor_id = str(payload.get("sub", ""))
    exp_ts = payload.get("exp")
    if not jti or not doctor_id:
        return
    if db.get(RevokedToken, jti) is not None:
        return
    expires_at = (
        datetime.fromtimestamp(int(exp_ts), tz=timezone.utc)
        if isinstance(exp_ts, (int, float))
        else datetime.now(timezone.utc)
    )
    db.add(RevokedToken(jti=jti, doctor_id=doctor_id, expires_at=expires_at))
    db.commit()


def get_current_doctor(
    request: Request,
    db: Session = Depends(get_db),
) -> Doctor:
    """FastAPI dependency validating JWT, revocation, hospital binding, and active status."""
    token, source = extract_token_and_source(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    enforce_cookie_csrf(request, source)

    secret = get_jwt_secret(request)
    payload = decode_access_token(token, secret=secret)

    # Check server-side revocation list
    if db.get(RevokedToken, str(payload["jti"])) is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been signed out. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    doctor = db.get(Doctor, str(payload["sub"]))
    if doctor is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Strict hospital association verification (never trust frontend-supplied hospital IDs)
    if doctor.hospital_id != str(payload["hospital_id"]):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Hospital association mismatch.",
        )

    if doctor.status == "pending":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is pending hospital administrator approval.",
        )
    if doctor.status == "rejected":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account application was not approved.",
        )
    if doctor.status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled.",
        )

    request.state.token_payload = payload
    return doctor


def require_hospital_admin(doctor: Doctor = Depends(get_current_doctor)) -> Doctor:
    """FastAPI dependency restricting administrative routes to active hospital admins."""
    if doctor.role != "hospital_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Hospital administrator privileges required.",
        )
    return doctor
