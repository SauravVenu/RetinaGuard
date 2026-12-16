"""Phase 9: Argon2id password hashing, JWT tokens, HttpOnly cookie/CSRF handling, and RBAC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import secrets
from typing import Any, Optional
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

_PASSWORD_HASHER = PasswordHasher()
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)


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
    """Resolve JWT signing secret from app state, environment, or ephemeral dev fallback."""
    if request is not None:
        app_secret = getattr(request.app.state, "jwt_secret", None)
        if isinstance(app_secret, str) and app_secret:
            return app_secret
    env_secret = os.environ.get("RETINAGUARD_JWT_SECRET", "").strip()
    if env_secret and env_secret != "replace-with-strong-random-secret":
        return env_secret
    return _EPHEMERAL_DEV_SECRET


def get_jwt_expire_minutes() -> int:
    raw = os.environ.get("RETINAGUARD_JWT_EXPIRE_MINUTES", "30").strip()
    try:
        minutes = int(raw)
        return max(1, min(minutes, 1440))
    except ValueError:
        return 30


def is_cookie_secure() -> bool:
    return os.environ.get("RETINAGUARD_COOKIE_SECURE", "false").lower() == "true"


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


def set_auth_cookie(response: Response, token: str, max_age_seconds: int) -> None:
    """Attach the JWT in an HttpOnly SameSite=Lax cookie."""
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=is_cookie_secure(),
        samesite="lax",
        max_age=max_age_seconds,
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    """Clear the HttpOnly session cookie on logout."""
    response.delete_cookie(
        key=AUTH_COOKIE_NAME,
        httponly=True,
        secure=is_cookie_secure(),
        samesite="lax",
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
