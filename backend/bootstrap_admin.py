"""Controlled one-time CLI provisioning for the first hospital administrator.

Security guarantees:
- Never exposed over HTTP / public endpoints.
- No hardcoded administrator credentials.
- Strictly one-time per hospital: refuses to run if the target hospital already
  has a provisioned ``hospital_admin`` account.
- Enforces minimum 12-character password length and Argon2id hashing.

Usage:
    python -m backend.bootstrap_admin \\
        --hospital-code RG-CLINIC \\
        --hospital-name "RetinaGuard Clinical Center" \\
        --login-id ADMIN-001 \\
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

from backend.auth import hash_password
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
    login_id: str,
    full_name: str,
    password: str,
    email: Optional[str] = None,
    database_url: Optional[str] = None,
) -> tuple[str, str]:
    """Provision the initial hospital_admin account for a hospital exactly once.

    Returns ``(hospital_id, admin_doctor_id)`` on success.
    Raises ``BootstrapAlreadyCompletedError`` if the hospital already has an admin.
    """
    code = hospital_code.strip()
    name = hospital_name.strip()
    cleaned_login = login_id.strip()
    cleaned_name = full_name.strip()
    cleaned_email = email.strip().lower() if email and email.strip() else None

    if not HOSPITAL_CODE_PATTERN.match(code):
        raise ValueError(
            "Invalid hospital_code format (2-32 chars, letters/digits/._-, starting with alphanumeric)."
        )
    if len(name) < 2:
        raise ValueError("hospital_name must be at least 2 characters.")
    if not LOGIN_ID_PATTERN.match(cleaned_login):
        raise ValueError("Invalid login_id format.")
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
                select(Hospital).where(Hospital.code == code)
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

            existing_login = db.execute(
                select(Doctor).where(
                    Doctor.hospital_id == hospital.id,
                    Doctor.hospital_login_id == cleaned_login,
                )
            ).scalar_one_or_none()
            if existing_login is not None:
                raise ValueError(
                    f"Login ID '{cleaned_login}' is already registered under hospital '{code}'."
                )

            admin = Doctor(
                hospital_id=hospital.id,
                hospital_login_id=cleaned_login,
                full_name=cleaned_name,
                email=cleaned_email,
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
    parser.add_argument("--hospital-code", required=True, help="Unique hospital code (e.g. RG-CLINIC)")
    parser.add_argument("--hospital-name", required=True, help="Display name of the hospital")
    parser.add_argument("--login-id", required=True, help="Hospital login ID for the administrator")
    parser.add_argument("--full-name", required=True, help="Full name of the administrator")
    parser.add_argument("--email", default=None, help="Optional administrator email")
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
            login_id=args.login_id,
            full_name=args.full_name,
            password=password,
            email=args.email,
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
