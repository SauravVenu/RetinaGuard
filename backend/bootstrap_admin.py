"""Controlled one-time CLI provisioning for the first hospital administrator.

Security guarantees:
- Never exposed over HTTP / public endpoints.
- No hardcoded administrator credentials.
- Strictly one-time per hospital: refuses to run if the target hospital already
  has a provisioned ``hospital_admin`` account.
- Enforces minimum 12-character password length and Argon2id hashing.

Usage:
    python -m backend.bootstrap_admin \\
        --hospital-code ASTER \\
        --hospital-name "Aster Hospital" \\
        --email admin@asterhospital.com \\
        --full-name "Dr. Clinic Administrator"
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import sys
from typing import Optional

from sqlalchemy import func, select

from backend.auth import hash_password, normalize_and_validate_email
from backend.db import create_db_engine, create_session_factory, init_db_schema
from backend.models import Doctor, Hospital

HOSPITAL_CODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,31}$")
LOGIN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{2,60}$")
MIN_ADMIN_PASSWORD_LENGTH = 12


class BootstrapAlreadyCompletedError(RuntimeError):
    """Raised when attempting to re-run bootstrap for a hospital that already has an admin."""


def bootstrap_first_hospital_admin(
    *,
    hospital_code: str,
    hospital_name: str,
    full_name: str,
    password: str,
    email: Optional[str] = None,
    login_id: Optional[str] = None,
    database_url: Optional[str] = None,
) -> tuple[str, str]:
    """Provision the initial hospital_admin account for a hospital exactly once.

    Requires a valid, globally unique administrator email (any domain, normalized
    via trim + lowercase). Returns ``(hospital_id, admin_doctor_id)`` on success.
    Raises ``BootstrapAlreadyCompletedError`` if the hospital already has an admin.
    """
    code = hospital_code.strip()
    name = hospital_name.strip()
    raw_email = (email if email is not None else (login_id or "")).strip()
    normalized_email = normalize_and_validate_email(raw_email)
    cleaned_name = full_name.strip()

    if not HOSPITAL_CODE_PATTERN.match(code):
        raise ValueError(
            "Invalid hospital_code format (2-32 chars, letters/digits/._-, starting with alphanumeric)."
        )
    if len(name) < 2:
        raise ValueError("hospital_name must be at least 2 characters.")
    if len(cleaned_name) < 2:
        raise ValueError("full_name must be at least 2 characters.")
    if not password or len(password) < MIN_ADMIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Administrator password must be at least {MIN_ADMIN_PASSWORD_LENGTH} characters."
        )

    engine = create_db_engine(database_url)
    try:
        init_db_schema(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as db:
            hospital = db.execute(
                select(Hospital).where(func.upper(Hospital.code) == code.upper())
            ).scalar_one_or_none()
            if hospital is None:
                hospital = Hospital(code=code, name=name)
                db.add(hospital)
                db.flush()

            existing_admin_count = db.execute(
                select(func.count(Doctor.id)).where(
                    Doctor.hospital_id == hospital.id,
                    Doctor.role == "hospital_admin",
                )
            ).scalar_one()
            if existing_admin_count > 0:
                raise BootstrapAlreadyCompletedError(
                    f"Hospital '{code}' already has a provisioned hospital_admin. "
                    "One-time bootstrap cannot be reused."
                )

            existing_email = db.execute(
                select(Doctor).where(func.lower(Doctor.email) == normalized_email)
            ).scalar_one_or_none()
            if existing_email is not None:
                raise ValueError(
                    f"Email '{normalized_email}' is already registered in RetinaGuard."
                )

            admin = Doctor(
                hospital_id=hospital.id,
                hospital_login_id=normalized_email,
                full_name=cleaned_name,
                email=normalized_email,
                password_hash=hash_password(password),
                role="hospital_admin",
                status="active",
            )
            db.add(admin)
            db.commit()
            return hospital.id, admin.id
    finally:
        engine.dispose()


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-time provisioning of the first RetinaGuard hospital_admin account."
    )
    parser.add_argument("--hospital-code", required=True, help="Unique hospital code (e.g. ASTER, BMH)")
    parser.add_argument("--hospital-name", required=True, help="Display name of the hospital")
    parser.add_argument("--email", required=True, help="Administrator email address (any valid domain)")
    parser.add_argument("--full-name", required=True, help="Full name of the administrator")
    parser.add_argument("--database-url", default=None, help="Optional database URL override")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    password = os.environ.get("RETINAGUARD_BOOTSTRAP_ADMIN_PASSWORD", "")
    if not password:
        password = getpass.getpass("Enter initial hospital administrator password (min 12 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("ERROR: Passwords do not match.", file=sys.stderr)
            return 1

    try:
        hospital_id, admin_id = bootstrap_first_hospital_admin(
            hospital_code=args.hospital_code,
            hospital_name=args.hospital_name,
            email=args.email,
            full_name=args.full_name,
            password=password,
            database_url=args.database_url,
        )
    except (BootstrapAlreadyCompletedError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        password = ""

    print(
        f"Provisioned initial hospital_admin successfully "
        f"(hospital_code={args.hospital_code}, hospital_id={hospital_id}, admin_id={admin_id})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
