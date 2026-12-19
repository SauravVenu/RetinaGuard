"""Phase 11: Email-based, multi-hospital authentication (Option A) and migration 0005 tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from backend.bootstrap_admin import (
    BootstrapAlreadyCompletedError,
    bootstrap_first_hospital_admin,
)
from backend.db import create_db_engine, create_session_factory
from backend.main import create_app
from backend.models import Doctor

TEST_JWT_SECRET = "test-only-retinaguard-phase11-email-auth-secret-0123456789"


def _create_app(tmp_path: Path):
    db_file = tmp_path / "phase11_auth.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        env="test",
        require_auth=True,
        storage_dir=str(tmp_path / "private_storage"),
    )
    return app, db_url


def test_alembic_0005_unique_doctor_email_upgrade_downgrade_and_postgres_ddl(
    tmp_path: Path,
) -> None:
    """Verify migration 0005 upgrades, downgrades cleanly on SQLite, and emits valid PostgreSQL DDL."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0005.db"
    sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"

    env = os.environ.copy()
    env["DATABASE_URL"] = sqlite_url

    up = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up.returncode == 0, f"alembic upgrade head failed: {up.stderr}\n{up.stdout}"

    engine = create_db_engine(sqlite_url)
    with engine.connect() as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'doctors'"
                )
            )
        }
    assert "uq_doctors_email_lower" in indexes
    engine.dispose()

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0004_rejected_doctor_status"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade 0004 failed: {down.stderr}\n{down.stdout}"

    engine_after = create_db_engine(sqlite_url)
    with engine_after.connect() as conn:
        indexes_after = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'doctors'"
                )
            )
        }
    assert "uq_doctors_email_lower" not in indexes_after
    engine_after.dispose()

    # Offline PostgreSQL DDL verification
    pg_env = os.environ.copy()
    pg_env["DATABASE_URL"] = "postgresql+psycopg://user:pass@localhost:5432/retinaguard"
    pg_sql = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=str(repo_root),
        env=pg_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pg_sql.returncode == 0, f"Postgres DDL check failed: {pg_sql.stderr}"
    assert "uq_doctors_email_lower" in pg_sql.stdout
    assert "lower(email)" in pg_sql.stdout.lower()
    assert "where email is not null" in pg_sql.stdout.lower()
    assert "duplicate non-null email group" in pg_sql.stdout.lower()


def test_alembic_0005_aborts_before_modifying_rows_when_normalization_creates_duplicates(
    tmp_path: Path,
) -> None:
    """Migration 0005 must detect case/whitespace duplicates and abort before modifying any row."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0005_dups.db"
    sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"

    env = os.environ.copy()
    env["DATABASE_URL"] = sqlite_url

    # Upgrade to 0004 (before unique email index exists)
    up_0004 = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "0004_rejected_doctor_status"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up_0004.returncode == 0, f"alembic upgrade 0004 failed: {up_0004.stderr}"

    # Seed two hospitals with two doctors whose emails collide only after lower(trim(email))
    engine = create_db_engine(sqlite_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO hospitals (id, name, code, created_at) "
                "VALUES ('h1', 'Aster Hospital', 'ASTER', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO hospitals (id, name, code, created_at) "
                "VALUES ('h2', 'Baby Memorial', 'BMH', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d1', 'h1', 'DOC-1', 'Dr. One', '  Dr.Shared@Gmail.com ', 'hash1', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d2', 'h2', 'DOC-2', 'Dr. Two', 'dr.shared@gmail.com', 'hash2', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
    engine.dispose()

    # Attempting upgrade to head MUST fail with an actionable error before modifying records
    up_head = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up_head.returncode != 0
    combined_err = (up_head.stderr + "\n" + up_head.stdout).lower()
    assert "aborted before modifying any records" in combined_err
    assert "duplicate non-null email group" in combined_err

    # Confirm zero rows were modified, deleted, merged, or reassigned, and revision stayed at 0004
    engine_check = create_db_engine(sqlite_url)
    with engine_check.connect() as conn:
        rows = conn.execute(
            text("SELECT id, hospital_id, email FROM doctors ORDER BY id")
        ).fetchall()
        assert rows == [
            ("d1", "h1", "  Dr.Shared@Gmail.com "),
            ("d2", "h2", "dr.shared@gmail.com"),
        ]
        rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev == "0004_rejected_doctor_status"
        indexes = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'doctors'"
                )
            )
        }
        assert "uq_doctors_email_lower" not in indexes
    engine_check.dispose()


def test_alembic_0005_preserves_null_emails_enforces_case_insensitive_uniqueness_and_downgrades(
    tmp_path: Path,
) -> None:
    """Verify NULL emails are allowed, non-null emails normalize, DB enforces uniqueness, and downgrade drops index."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0005_nulls.db"
    sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"

    env = os.environ.copy()
    env["DATABASE_URL"] = sqlite_url

    up_0004 = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "0004_rejected_doctor_status"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up_0004.returncode == 0, f"alembic upgrade 0004 failed: {up_0004.stderr}"

    engine = create_db_engine(sqlite_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO hospitals (id, name, code, created_at) "
                "VALUES ('h1', 'Aster Hospital', 'ASTER', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO hospitals (id, name, code, created_at) "
                "VALUES ('h2', 'Baby Memorial', 'BMH', '2026-12-20T00:00:00+00:00')"
            )
        )
        # Two legacy rows with NULL email + one row with mixed-case/whitespace email
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d-null-1', 'h1', 'LEGACY-1', 'Dr. Legacy One', NULL, 'hash1', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d-null-2', 'h2', 'LEGACY-2', 'Dr. Legacy Two', NULL, 'hash2', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d-mixed', 'h1', 'DOC-MIX', 'Dr. Mixed', '  Mixed.Case@Example.COM  ', 'hash3', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
    engine.dispose()

    # Upgrade to head succeeds despite multiple NULL emails
    up_head = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up_head.returncode == 0, f"alembic upgrade head failed: {up_head.stderr}"

    engine_post = create_db_engine(sqlite_url)
    with engine_post.connect() as conn:
        rows = dict(
            conn.execute(text("SELECT id, email FROM doctors ORDER BY id")).fetchall()
        )
        assert rows["d-null-1"] is None
        assert rows["d-null-2"] is None
        assert rows["d-mixed"] == "mixed.case@example.com"

    # Inserting another NULL email is permitted by the partial unique index
    with engine_post.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d-null-3', 'h1', 'LEGACY-3', 'Dr. Legacy Three', NULL, 'hash4', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )

    # Inserting a case-insensitive duplicate email in a DIFFERENT hospital is blocked at DB level
    with pytest.raises(IntegrityError):
        with engine_post.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO doctors "
                    "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                    "VALUES ('d-dup-cross', 'h2', 'DOC-DUP', 'Dr. Dup', 'MIXED.CASE@example.com', 'hash5', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
                )
            )
    engine_post.dispose()

    # Downgrade drops the index; normalized email remains lowercase/trimmed (documented irreversible normalization)
    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0004_rejected_doctor_status"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade failed: {down.stderr}"

    engine_down = create_db_engine(sqlite_url)
    with engine_down.connect() as conn:
        indexes_after = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'doctors'"
                )
            )
        }
        assert "uq_doctors_email_lower" not in indexes_after
        email_after = conn.execute(
            text("SELECT email FROM doctors WHERE id = 'd-mixed'")
        ).scalar_one()
        assert email_after == "mixed.case@example.com"
    engine_down.dispose()


def test_multi_hospital_email_signup_global_uniqueness_and_email_only_login(
    tmp_path: Path,
) -> None:
    """Verify Option A: any valid email domain, global uniqueness, email-only login, admin isolation."""
    app, db_url = _create_app(tmp_path)

    with TestClient(app) as client:
        # Provision two independent hospitals with arbitrary names and unique codes
        aster_hosp_id, _ = bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            email="Admin.Aster@asterhospital.com",
            full_name="Dr. Aster Admin",
            password="AsterAdminPass#2026!",
            database_url=db_url,
        )
        bmh_hosp_id, _ = bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            email="admin.bmh@gmail.com",
            full_name="Dr. BMH Admin",
            password="BmhAdminPass#2026!",
            database_url=db_url,
        )
        assert aster_hosp_id != bmh_hosp_id

        # 1. Signup accepts Gmail, Yahoo, institutional, and '+'-alias emails; normalizes trim+lowercase
        reg_gmail = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Sourav Venu",
                "email": "  Sourav.Venu+Clinic@Gmail.com  ",
                "hospital_code": "aster",  # case-insensitive hospital code lookup
                "password": "DoctorPassword#2026",
            },
        )
        assert reg_gmail.status_code == 201, reg_gmail.text
        doc_aster = reg_gmail.json()["doctor"]
        assert doc_aster["email"] == "sourav.venu+clinic@gmail.com"
        assert doc_aster["hospital_login_id"] == "sourav.venu+clinic@gmail.com"
        assert doc_aster["hospital_id"] == aster_hosp_id
        assert doc_aster["hospital_code"] == "ASTER"
        assert doc_aster["hospital_name"] == "Aster Hospital"
        assert doc_aster["status"] == "pending"
        assert doc_aster["role"] == "doctor"

        reg_yahoo = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Meera Thomas",
                "email": "doctor.meera@yahoo.com",
                "hospital_code": "BMH",
                "password": "DoctorPassword#2026",
            },
        )
        assert reg_yahoo.status_code == 201, reg_yahoo.text
        doc_bmh = reg_yahoo.json()["doctor"]
        assert doc_bmh["hospital_id"] == bmh_hosp_id
        assert doc_bmh["hospital_code"] == "BMH"
        assert doc_bmh["status"] == "pending"

        # 2. Global email uniqueness enforced across DIFFERENT hospitals (case-insensitive)
        dup_cross_hospital = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Duplicate Across Hospitals",
                "email": "SOURAV.VENU+CLINIC@GMAIL.COM",
                "hospital_code": "BMH",
                "password": "DoctorPassword#2026",
            },
        )
        assert dup_cross_hospital.status_code == 409

        # 3. Unknown hospital code rejected (404), missing hospital code rejected (422), invalid email rejected (422)
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Unknown Hosp",
                    "email": "unknown.hosp@gmail.com",
                    "hospital_code": "NO-SUCH-HOSP",
                    "password": "DoctorPassword#2026",
                },
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Missing Code",
                    "email": "missing.code@gmail.com",
                    "password": "DoctorPassword#2026",
                },
            ).status_code
            == 422
        )
        for bad_email in ("not-an-email", "DR-001", "a..b@gmail.com", "@gmail.com", "a@b"):
            assert (
                client.post(
                    "/auth/register",
                    json={
                        "full_name": "Dr. Invalid Email",
                        "email": bad_email,
                        "hospital_code": "ASTER",
                        "password": "DoctorPassword#2026",
                    },
                ).status_code
                == 422
            )

        # 4. Login rejects extra fields such as hospital_code (422 — strict Email + Password only)
        assert (
            client.post(
                "/auth/login",
                json={
                    "email": "admin.aster@asterhospital.com",
                    "password": "AsterAdminPass#2026!",
                    "hospital_code": "ASTER",
                },
            ).status_code
            == 422
        )

        # 5. Admins log in with email + password only (case-insensitive email); hospital derived from DB
        aster_admin_login = client.post(
            "/auth/login",
            json={
                "email": "  ADMIN.ASTER@ASTERHOSPITAL.COM ",
                "password": "AsterAdminPass#2026!",
            },
        )
        assert aster_admin_login.status_code == 200, aster_admin_login.text
        aster_admin_body = aster_admin_login.json()
        assert aster_admin_body["doctor"]["hospital_id"] == aster_hosp_id
        assert aster_admin_body["doctor"]["hospital_code"] == "ASTER"
        aster_headers = {"Authorization": f"Bearer {aster_admin_body['access_token']}"}

        bmh_admin_login = client.post(
            "/auth/login",
            json={"email": "admin.bmh@gmail.com", "password": "BmhAdminPass#2026!"},
        )
        assert bmh_admin_login.status_code == 200, bmh_admin_login.text
        bmh_headers = {"Authorization": f"Bearer {bmh_admin_login.json()['access_token']}"}

        # 6. Pending doctor cannot log in (403)
        assert (
            client.post(
                "/auth/login",
                json={"email": "sourav.venu+clinic@gmail.com", "password": "DoctorPassword#2026"},
            ).status_code
            == 403
        )

        # 7. Cross-hospital admin isolation: BMH admin cannot see/approve/reject Aster's doctor
        bmh_list = client.get("/auth/admin/doctors", headers=bmh_headers).json()
        assert all(d["id"] != doc_aster["id"] for d in bmh_list)
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_aster['id']}/approve", headers=bmh_headers
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_aster['id']}/reject", headers=bmh_headers
            ).status_code
            == 404
        )

        # 8. Aster admin approves Aster doctor; BMH admin rejects BMH doctor
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_aster['id']}/approve", headers=aster_headers
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_bmh['id']}/reject", headers=bmh_headers
            ).status_code
            == 200
        )

        # 9. Approved Aster doctor logs in with email + password only -> backend derives Aster hospital_id
        doc_login = client.post(
            "/auth/login",
            json={"email": "Sourav.Venu+Clinic@GMAIL.com", "password": "DoctorPassword#2026"},
        )
        assert doc_login.status_code == 200, doc_login.text
        doc_body = doc_login.json()
        assert doc_body["doctor"]["email"] == "sourav.venu+clinic@gmail.com"
        assert doc_body["doctor"]["hospital_id"] == aster_hosp_id
        assert doc_body["doctor"]["hospital_code"] == "ASTER"

        # Rejected BMH doctor cannot log in (403)
        assert (
            client.post(
                "/auth/login",
                json={"email": "doctor.meera@yahoo.com", "password": "DoctorPassword#2026"},
            ).status_code
            == 403
        )

        # Verify normalized email stored in DB
        engine = create_db_engine(db_url)
        with create_session_factory(engine)() as db:
            stored = db.execute(
                select(Doctor).where(Doctor.id == doc_aster["id"])
            ).scalar_one()
            assert stored.email == "sourav.venu+clinic@gmail.com"
            assert stored.hospital_login_id == "sourav.venu+clinic@gmail.com"
        engine.dispose()


def test_bootstrap_admin_requires_valid_unique_email(tmp_path: Path) -> None:
    """Verify bootstrap_first_hospital_admin validates emails and enforces global uniqueness."""
    db_file = tmp_path / "bootstrap_email.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Reject non-email identifier
    with pytest.raises(ValueError, match="valid email"):
        bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            email="NOT-AN-EMAIL",
            full_name="Dr. Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )

    # First hospital admin succeeds with Gmail address
    hosp_a_id, admin_a_id = bootstrap_first_hospital_admin(
        hospital_code="ASTER",
        hospital_name="Aster Hospital",
        email="  Admin.One@Gmail.com  ",
        full_name="Dr. Aster Admin",
        password="StrongAdminPass#2026!",
        database_url=db_url,
    )
    assert hosp_a_id and admin_a_id

    # Re-running bootstrap for same hospital blocked
    with pytest.raises(BootstrapAlreadyCompletedError):
        bootstrap_first_hospital_admin(
            hospital_code="aster",
            hospital_name="Aster Hospital",
            email="second.admin@gmail.com",
            full_name="Dr. Second Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )

    # Reusing the same email for a DIFFERENT hospital is rejected (global email uniqueness)
    with pytest.raises(ValueError, match="already registered"):
        bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            email="admin.one@gmail.com",
            full_name="Dr. BMH Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )
