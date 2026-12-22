"""Phase 11: Doctor ID multi-hospital authentication and migration 0005_unique_doctor_id tests."""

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

TEST_JWT_SECRET = "test-only-retinaguard-phase11-doctor-id-auth-secret-0123456789"


def _create_app(tmp_path: Path):
    db_file = tmp_path / "phase11_doctor_id.db"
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


def test_alembic_0005_unique_doctor_id_upgrade_downgrade_and_postgres_ddl(
    tmp_path: Path,
) -> None:
    """Verify migration 0005_unique_doctor_id upgrades/downgrades on SQLite and emits valid PostgreSQL DDL."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0005_docid.db"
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
    assert "uq_doctors_login_id_lower" in indexes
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
    assert "uq_doctors_login_id_lower" not in indexes_after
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
    assert "uq_doctors_login_id_lower" in pg_sql.stdout
    assert "lower(hospital_login_id)" in pg_sql.stdout.lower()
    assert "duplicate doctor id group" in pg_sql.stdout.lower()


def test_alembic_0005_aborts_before_modifying_rows_on_duplicate_doctor_ids(
    tmp_path: Path,
) -> None:
    """Migration 0005 must detect case/whitespace Doctor ID collisions and abort before modifying any row."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0005_dups.db"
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
                "VALUES ('h2', 'Baby Memorial Hospital', 'BMH', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d1', 'h1', ' sv1234 ', 'Dr. One', NULL, 'hash1', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO doctors "
                "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                "VALUES ('d2', 'h2', 'SV1234', 'Dr. Two', NULL, 'hash2', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
            )
        )
    engine.dispose()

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
    assert "duplicate doctor id group" in combined_err

    # Confirm zero rows were modified and revision remained at 0004
    engine_check = create_db_engine(sqlite_url)
    with engine_check.connect() as conn:
        rows = conn.execute(
            text("SELECT id, hospital_id, hospital_login_id FROM doctors ORDER BY id")
        ).fetchall()
        assert rows == [
            ("d1", "h1", " sv1234 "),
            ("d2", "h2", "SV1234"),
        ]
        rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert rev == "0004_rejected_doctor_status"
    engine_check.dispose()


def test_doctor_id_multi_hospital_registration_login_uniqueness_and_isolation(
    tmp_path: Path,
) -> None:
    """Verify Doctor ID login, hospital code registration, global case-insensitive uniqueness, and isolation."""
    app, db_url = _create_app(tmp_path)

    with TestClient(app) as client:
        aster_hosp_id, _ = bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="ADMIN-ASTER",
            full_name="Dr. Aster Admin",
            password="AsterAdminPass#2026!",
            database_url=db_url,
        )
        bmh_hosp_id, _ = bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            login_id="ADMIN-BMH",
            full_name="Dr. BMH Admin",
            password="BmhAdminPass#2026!",
            database_url=db_url,
        )
        assert aster_hosp_id != bmh_hosp_id

        # 1. Doctor registers with Doctor ID + Hospital Code (case-insensitive normalization)
        reg_aster = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Sourav Venu",
                "doctor_id": "  sv1234  ",
                "hospital_code": "aster",
                "password": "DoctorPassword#2026",
            },
        )
        assert reg_aster.status_code == 201, reg_aster.text
        doc_aster = reg_aster.json()["doctor"]
        assert doc_aster["hospital_login_id"] == "SV1234"
        assert doc_aster["hospital_id"] == aster_hosp_id
        assert doc_aster["hospital_code"] == "ASTER"
        assert doc_aster["hospital_name"] == "Aster Hospital"
        assert doc_aster["status"] == "pending"
        assert doc_aster["role"] == "doctor"

        # 2. Global case-insensitive uniqueness across DIFFERENT hospitals -> 409
        dup_cross = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Duplicate Cross Hospital",
                "doctor_id": "SV1234",
                "hospital_code": "BMH",
                "password": "DoctorPassword#2026",
            },
        )
        assert dup_cross.status_code == 409

        # Register a separate doctor at BMH
        reg_bmh = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Meera Thomas",
                "doctor_id": "BMH-DOC-01",
                "hospital_code": "BMH",
                "password": "DoctorPassword#2026",
            },
        )
        assert reg_bmh.status_code == 201, reg_bmh.text
        doc_bmh = reg_bmh.json()["doctor"]

        # 3. Malformed Doctor IDs, missing hospital code, unregistered hospital code, and extra fields rejected
        for bad_id in ("ab", "bad id", "doc@mail.com", "-BADID", ""):
            assert (
                client.post(
                    "/auth/register",
                    json={
                        "full_name": "Dr. Invalid",
                        "doctor_id": bad_id,
                        "hospital_code": "ASTER",
                        "password": "DoctorPassword#2026",
                    },
                ).status_code
                == 422
            )
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Missing Code",
                    "doctor_id": "DOC-NOCODE",
                    "password": "DoctorPassword#2026",
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Unknown Hosp",
                    "doctor_id": "DOC-UNKNOWN-H",
                    "hospital_code": "UNKNOWN-HOSP",
                    "password": "DoctorPassword#2026",
                },
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Escalate",
                    "doctor_id": "DOC-ESC-1",
                    "hospital_code": "ASTER",
                    "password": "DoctorPassword#2026",
                    "role": "hospital_admin",
                },
            ).status_code
            == 422
        )

        # 4. Login rejects hospital_code extra field (422 — Doctor ID + Password only)
        assert (
            client.post(
                "/auth/login",
                json={
                    "doctor_id": "ADMIN-ASTER",
                    "password": "AsterAdminPass#2026!",
                    "hospital_code": "ASTER",
                },
            ).status_code
            == 422
        )

        # 5. Admins log in with Doctor ID + Password only (case-insensitive)
        aster_admin_login = client.post(
            "/auth/login",
            json={"doctor_id": "admin-aster", "password": "AsterAdminPass#2026!"},
        )
        assert aster_admin_login.status_code == 200, aster_admin_login.text
        aster_headers = {"Authorization": f"Bearer {aster_admin_login.json()['access_token']}"}

        bmh_admin_login = client.post(
            "/auth/login",
            json={"doctor_id": "ADMIN-BMH", "password": "BmhAdminPass#2026!"},
        )
        assert bmh_admin_login.status_code == 200, bmh_admin_login.text
        bmh_headers = {"Authorization": f"Bearer {bmh_admin_login.json()['access_token']}"}

        # 6. Pending doctor cannot log in (403); wrong password returns generic 401
        assert (
            client.post(
                "/auth/login",
                json={"doctor_id": "SV1234", "password": "DoctorPassword#2026"},
            ).status_code
            == 403
        )
        wrong_pw = client.post(
            "/auth/login",
            json={"doctor_id": "SV1234", "password": "WrongPassword#99"},
        )
        unknown_id = client.post(
            "/auth/login",
            json={"doctor_id": "UNKNOWN999", "password": "WrongPassword#99"},
        )
        assert wrong_pw.status_code == 401
        assert unknown_id.status_code == 401
        assert wrong_pw.json()["detail"] == unknown_id.json()["detail"]

        # 7. Cross-hospital admin isolation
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

        # 8. Aster admin approves SV1234; BMH admin rejects BMH-DOC-01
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

        # 9. Approved doctor logs in with Doctor ID + Password (case-insensitive) -> hospital derived from DB
        doc_login = client.post(
            "/auth/login",
            json={"doctor_id": "sv1234", "password": "DoctorPassword#2026"},
        )
        assert doc_login.status_code == 200, doc_login.text
        doc_body = doc_login.json()
        assert doc_body["doctor"]["hospital_login_id"] == "SV1234"
        assert doc_body["doctor"]["hospital_id"] == aster_hosp_id
        assert doc_body["doctor"]["hospital_code"] == "ASTER"

        # Rejected doctor cannot log in (403)
        assert (
            client.post(
                "/auth/login",
                json={"doctor_id": "BMH-DOC-01", "password": "DoctorPassword#2026"},
            ).status_code
            == 403
        )

        # Disabled doctor cannot log in (403)
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_aster['id']}/disable", headers=aster_headers
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/auth/login",
                json={"doctor_id": "SV1234", "password": "DoctorPassword#2026"},
            ).status_code
            == 403
        )

        # Verify DB-level case-insensitive uniqueness blocks direct cross-hospital duplicate
        engine = create_db_engine(db_url)
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO doctors "
                        "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                        f"VALUES ('d-db-dup', '{bmh_hosp_id}', 'sv1234', 'Dup', NULL, 'h', 'doctor', 'active', '2026-12-20T00:00:00+00:00')"
                    )
                )
        with create_session_factory(engine)() as db:
            stored = db.execute(select(Doctor).where(Doctor.id == doc_aster["id"])).scalar_one()
            assert stored.hospital_login_id == "SV1234"
        engine.dispose()


def test_bootstrap_admin_enforces_global_doctor_id_uniqueness(tmp_path: Path) -> None:
    """Verify bootstrap_first_hospital_admin validates Doctor ID and prevents cross-hospital collisions."""
    db_file = tmp_path / "bootstrap_docid.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    with pytest.raises(ValueError, match="valid Doctor ID"):
        bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="bad@id",
            full_name="Dr. Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )

    hosp_a_id, admin_a_id = bootstrap_first_hospital_admin(
        hospital_code="aster",
        hospital_name="Aster Hospital",
        login_id="  admin-shared  ",
        full_name="Dr. Aster Admin",
        password="StrongAdminPass#2026!",
        database_url=db_url,
    )
    assert hosp_a_id and admin_a_id

    # Re-running bootstrap for same hospital blocked
    with pytest.raises(BootstrapAlreadyCompletedError):
        bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="ADMIN-SECOND",
            full_name="Dr. Second Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )

    # Reusing the same Doctor ID (case-insensitive) for a DIFFERENT hospital is rejected
    with pytest.raises(ValueError, match="already registered"):
        bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            login_id="ADMIN-SHARED",
            full_name="Dr. BMH Admin",
            password="StrongAdminPass#2026!",
            database_url=db_url,
        )


def test_transient_database_error_returns_503_not_401_and_subsequent_login_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify transient DB failures during /auth/login return 503 (never false 401) and recovery succeeds."""
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    app, db_url = _create_app(tmp_path)
    with TestClient(app) as client:
        bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="SP1234",
            full_name="Dr. Sourav Venu",
            password="SpAdminPassword#2026!",
            database_url=db_url,
        )

        # Repeated valid logins succeed consistently
        for _ in range(3):
            ok = client.post(
                "/auth/login",
                json={"doctor_id": "SP1234", "password": "SpAdminPassword#2026!"},
            )
            assert ok.status_code == 200

        # Simulate transient database outage on login -> MUST return 503, NOT 401
        orig_execute = Session.execute

        def _transient_db_failure(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("connection timed out"))

        monkeypatch.setattr(Session, "execute", _transient_db_failure)
        outage = client.post(
            "/auth/login",
            json={"doctor_id": "SP1234", "password": "SpAdminPassword#2026!"},
        )
        assert outage.status_code == 503
        assert "temporarily unavailable" in outage.json()["detail"].lower()
        assert "invalid" not in outage.json()["detail"].lower()

        # Restore DB -> immediate subsequent login succeeds and /auth/me restores session
        monkeypatch.setattr(Session, "execute", orig_execute)
        recovered = client.post(
            "/auth/login",
            json={"doctor_id": "SP1234", "password": "SpAdminPassword#2026!"},
        )
        assert recovered.status_code == 200
        me = client.get("/auth/me")
        assert me.status_code == 200
        assert me.json()["hospital_login_id"] == "SP1234"

