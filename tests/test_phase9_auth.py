"""Phase 9 Step A: Database foundation, Argon2id/JWT auth, RBAC, and migration tests."""

from __future__ import annotations

from datetime import timedelta
import io
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import inspect, select

from backend.auth import (
    AUTH_COOKIE_NAME,
    CSRF_HEADER_EXPECTED,
    CSRF_HEADER_NAME,
    create_access_token,
    hash_password,
    parse_bool_env,
    validate_runtime_security_config,
    verify_password,
)
from backend.bootstrap_admin import (
    BootstrapAlreadyCompletedError,
    bootstrap_first_hospital_admin,
)
from backend.db import create_db_engine, create_session_factory, init_db_schema
from backend.main import create_app
from backend.models import Doctor, Hospital, RevokedToken


TEST_JWT_SECRET = "test-only-retinaguard-phase9-jwt-secret-0123456789"


def _make_png_bytes() -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[16:48, 16:48] = [180, 120, 80]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _create_auth_test_app(
    tmp_path: Path,
    *,
    require_auth: bool | None = None,
    env: str = "test",
):
    db_file = tmp_path / "phase9_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        require_auth=require_auth,
        env=env,
    )
    return app, db_url


def _seed_hospital_and_admin(
    db_url: str,
    *,
    hospital_code: str,
    hospital_name: str,
    admin_email: str,
    admin_password: str,
) -> tuple[str, str]:
    normalized_email = admin_email.strip().lower()
    engine = create_db_engine(db_url)
    init_db_schema(engine)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as db:
        hospital = db.execute(
            select(Hospital).where(Hospital.code == hospital_code)
        ).scalar_one_or_none()
        if hospital is None:
            hospital = Hospital(name=hospital_name, code=hospital_code)
            db.add(hospital)
            db.flush()

        admin = Doctor(
            hospital_id=hospital.id,
            hospital_login_id=normalized_email,
            full_name=f"Admin {hospital_code}",
            email=normalized_email,
            password_hash=hash_password(admin_password),
            role="hospital_admin",
            status="active",
        )
        db.add(admin)
        db.commit()
        return hospital.id, admin.id


def test_argon2id_password_hashing_and_verification() -> None:
    raw = "ClinicPass#2026!"
    h1 = hash_password(raw)
    h2 = hash_password(raw)

    assert h1.startswith("$argon2id$")
    assert h1 != raw
    assert h1 != h2  # unique random salt per hash
    assert verify_password(raw, h1) is True
    assert verify_password("WrongPass#2026!", h1) is False
    assert verify_password(raw, "not-a-valid-hash") is False


def test_alembic_upgrade_and_downgrade_sqlite_and_postgres_ddl(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_check.db"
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
    assert up.returncode == 0, f"alembic upgrade failed: {up.stderr}\n{up.stdout}"

    engine = create_db_engine(sqlite_url)
    tables = set(inspect(engine).get_table_names())
    assert {"hospitals", "doctors", "revoked_tokens", "alembic_version"}.issubset(tables)
    engine.dispose()

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "base"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade failed: {down.stderr}\n{down.stdout}"

    engine_after = create_db_engine(sqlite_url)
    tables_after = set(inspect(engine_after).get_table_names())
    assert "hospitals" not in tables_after
    assert "doctors" not in tables_after
    assert "revoked_tokens" not in tables_after
    engine_after.dispose()

    # Verify PostgreSQL DDL compiles cleanly in offline --sql mode
    # (NOTE: This validates DDL generation only; live PostgreSQL RLS is not tested here.)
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
    assert "CREATE TABLE hospitals" in pg_sql.stdout
    assert "CREATE TABLE doctors" in pg_sql.stdout
    assert "CREATE TABLE revoked_tokens" in pg_sql.stdout


def test_registration_pending_blocking_and_generic_login_errors(tmp_path: Path) -> None:
    app, db_url = _create_auth_test_app(tmp_path)

    with TestClient(app) as client:
        # 1. Register new doctor -> 201, pending status, role=doctor
        reg = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Maya Nair",
                "email": "dr.nair@gmail.com",
                "hospital_code": "RG-CLINIC",
                "password": "StrongPassword#1",
            },
        )
        assert reg.status_code == 201
        reg_body = reg.json()
        assert reg_body["doctor"]["status"] == "pending"
        assert reg_body["doctor"]["role"] == "doctor"
        assert reg_body["doctor"]["email"] == "dr.nair@gmail.com"
        assert reg_body["doctor"]["hospital_login_id"] == "dr.nair@gmail.com"
        assert "password" not in reg_body["doctor"]

        # Verify password is stored as Argon2id hash, never plaintext
        engine = create_db_engine(db_url)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as db:
            doc = db.execute(
                select(Doctor).where(Doctor.email == "dr.nair@gmail.com")
            ).scalar_one()
            assert doc.password_hash.startswith("$argon2id$")
            assert "StrongPassword#1" not in doc.password_hash
        engine.dispose()

        # 2. Duplicate registration -> 409
        dup = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Maya Nair Duplicate",
                "email": "DR.NAIR@GMAIL.COM",
                "hospital_code": "RG-CLINIC",
                "password": "StrongPassword#1",
            },
        )
        assert dup.status_code == 409

        # 3. Pending doctor cannot log in -> 403
        pending_login = client.post(
            "/auth/login",
            json={"email": "dr.nair@gmail.com", "password": "StrongPassword#1"},
        )
        assert pending_login.status_code == 403
        assert "pending" in pending_login.json()["detail"].lower()

        # 4. Wrong password vs nonexistent user -> identical generic 401
        wrong_pw = client.post(
            "/auth/login",
            json={"email": "dr.nair@gmail.com", "password": "WrongPassword#99"},
        )
        unknown_user = client.post(
            "/auth/login",
            json={"email": "does-not-exist@example.com", "password": "WrongPassword#99"},
        )
        assert wrong_pw.status_code == 401
        assert unknown_user.status_code == 401
        assert wrong_pw.json()["detail"] == unknown_user.json()["detail"]


def test_admin_approval_tenant_isolation_cookie_csrf_and_logout_revocation(
    tmp_path: Path,
) -> None:
    app, db_url = _create_auth_test_app(tmp_path)

    with TestClient(app) as client:
        # Seed Hospital A admin (default RG-CLINIC) and Hospital B admin
        _, _ = _seed_hospital_and_admin(
            db_url,
            hospital_code="RG-CLINIC",
            hospital_name="RetinaGuard Clinical Center",
            admin_email="admin-a@rgclinic.example.com",
            admin_password="AdminPasswordA#1",
        )
        _, _ = _seed_hospital_and_admin(
            db_url,
            hospital_code="HOSP-B",
            hospital_name="Metro Eye Hospital",
            admin_email="admin-b@metroeye.example.com",
            admin_password="AdminPasswordB#1",
        )

        # Register a doctor in Hospital A (RG-CLINIC)
        reg_a = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Arjun Rao",
                "email": "dr.rao@asterhospital.com",
                "password": "DoctorPassword#1",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert reg_a.status_code == 201
        doc_a_id = reg_a.json()["doctor"]["id"]

        # Log in as Hospital B admin
        login_b = client.post(
            "/auth/login",
            json={
                "email": "admin-b@metroeye.example.com",
                "password": "AdminPasswordB#1",
            },
        )
        assert login_b.status_code == 200
        token_b = login_b.json()["access_token"]

        # Hospital B admin MUST NOT see or approve Hospital A's doctor
        list_b = client.get(
            "/auth/admin/doctors",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert list_b.status_code == 200
        assert all(d["id"] != doc_a_id for d in list_b.json())

        cross_approve = client.post(
            f"/auth/admin/doctors/{doc_a_id}/approve",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert cross_approve.status_code == 404

        # Log in as Hospital A admin and approve Hospital A's doctor
        login_a = client.post(
            "/auth/login",
            json={
                "email": "admin-a@rgclinic.example.com",
                "password": "AdminPasswordA#1",
            },
        )
        assert login_a.status_code == 200
        token_a = login_a.json()["access_token"]

        approve = client.post(
            f"/auth/admin/doctors/{doc_a_id}/approve",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert approve.status_code == 200
        assert approve.json()["doctor"]["status"] == "active"

        # Approved doctor logs in -> receives Bearer token + HttpOnly cookie
        doc_client = TestClient(app)
        with doc_client:
            doc_login = doc_client.post(
                "/auth/login",
                json={"email": "dr.rao@asterhospital.com", "password": "DoctorPassword#1"},
            )
            assert doc_login.status_code == 200
            doc_token = doc_login.json()["access_token"]
            set_cookie_header = doc_login.headers.get("set-cookie", "").lower()
            assert AUTH_COOKIE_NAME in set_cookie_header
            assert "httponly" in set_cookie_header
            assert "samesite=lax" in set_cookie_header

            # /auth/me works via HttpOnly cookie
            me_cookie = doc_client.get("/auth/me")
            assert me_cookie.status_code == 200
            assert me_cookie.json()["email"] == "dr.rao@asterhospital.com"
            assert me_cookie.json()["hospital_code"] == "RG-CLINIC"

            # Non-admin doctor cannot access admin endpoints -> 403
            forbidden_admin = doc_client.get(
                "/auth/admin/doctors",
                headers={"Authorization": f"Bearer {doc_token}"},
            )
            assert forbidden_admin.status_code == 403

            # Cookie-authenticated POST /auth/logout without CSRF header -> 403
            csrf_fail = doc_client.post("/auth/logout")
            assert csrf_fail.status_code == 403

            # Cookie-authenticated POST /auth/logout WITH CSRF header -> 200 & revokes JWT
            logout_ok = doc_client.post(
                "/auth/logout",
                headers={CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED},
            )
            assert logout_ok.status_code == 200

            # Reusing the revoked Bearer token immediately fails with 401
            reused = doc_client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {doc_token}"},
            )
            assert reused.status_code == 401

        # Verify revoked token persisted in revoked_tokens table
        engine = create_db_engine(db_url)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as db:
            revoked_rows = db.execute(select(RevokedToken)).scalars().all()
            assert len(revoked_rows) >= 1
        engine.dispose()

        # Hospital A admin disables doctor -> doctor login rejected with 403
        disable = client.post(
            f"/auth/admin/doctors/{doc_a_id}/disable",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert disable.status_code == 200
        assert disable.json()["doctor"]["status"] == "disabled"

        disabled_login = client.post(
            "/auth/login",
            json={"email": "dr.rao@asterhospital.com", "password": "DoctorPassword#1"},
        )
        assert disabled_login.status_code == 403
        assert "disabled" in disabled_login.json()["detail"].lower()


def test_expired_and_tampered_jwt_rejected(tmp_path: Path) -> None:
    app, db_url = _create_auth_test_app(tmp_path)

    with TestClient(app) as client:
        _, admin_id = _seed_hospital_and_admin(
            db_url,
            hospital_code="RG-CLINIC",
            hospital_name="RetinaGuard Clinical Center",
            admin_email="admin-exp@rgclinic.example.com",
            admin_password="AdminPasswordExp#1",
        )
        engine = create_db_engine(db_url)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as db:
            admin = db.get(Doctor, admin_id)
            assert admin is not None
            expired_token, _ = create_access_token(
                doctor=admin,
                secret=TEST_JWT_SECRET,
                expires_delta=timedelta(seconds=-5),
            )
            wrong_sig_token, _ = create_access_token(
                doctor=admin,
                secret="different-signing-secret-that-must-fail-0123456789",
                expires_delta=timedelta(minutes=5),
            )
        engine.dispose()

        assert (
            client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"}).status_code
            == 401
        )
        assert (
            client.get("/auth/me", headers={"Authorization": f"Bearer {wrong_sig_token}"}).status_code
            == 401
        )


def test_protected_predict_endpoint_enforces_authentication(tmp_path: Path) -> None:
    app, db_url = _create_auth_test_app(tmp_path, require_auth=True)
    png_bytes = _make_png_bytes()

    with TestClient(app) as client:
        _seed_hospital_and_admin(
            db_url,
            hospital_code="RG-CLINIC",
            hospital_name="RetinaGuard Clinical Center",
            admin_email="dr.auth.pred@rgclinic.example.com",
            admin_password="DoctorPredict#1",
        )

        # Unauthenticated request to protected /predict -> 401
        unauth = client.post(
            "/predict",
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert unauth.status_code == 401

        # Authenticated request -> 200
        login = client.post(
            "/auth/login",
            json={"email": "dr.auth.pred@rgclinic.example.com", "password": "DoctorPredict#1"},
        )
        assert login.status_code == 200
        token = login.json()["access_token"]

        authed = client.post(
            "/predict",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert authed.status_code == 200
        body = authed.json()
        assert body["predicted_grade"] in {0, 1, 2, 3, 4}
        assert len(body["probabilities"]) == 5



def test_production_security_defaults_fail_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("RETINAGUARD_ENV", raising=False)
    monkeypatch.delenv("RETINAGUARD_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("RETINAGUARD_COOKIE_SECURE", raising=False)
    monkeypatch.delenv("RETINAGUARD_JWT_SECRET", raising=False)

    # 1. Missing JWT secret in production -> refuses to start
    with pytest.raises(RuntimeError, match="RETINAGUARD_JWT_SECRET"):
        validate_runtime_security_config(
            env="production",
            require_auth=True,
            jwt_secret=None,
            cookie_secure=True,
            cors_origins=["https://clinic.example.org"],
        )

    # 2. Placeholder or short (<32 chars) JWT secret in production -> refuses to start
    with pytest.raises(RuntimeError, match="RETINAGUARD_JWT_SECRET"):
        validate_runtime_security_config(
            env="production",
            require_auth=True,
            jwt_secret="replace-with-strong-random-secret",
            cookie_secure=True,
            cors_origins=["https://clinic.example.org"],
        )
    with pytest.raises(RuntimeError, match="RETINAGUARD_JWT_SECRET"):
        validate_runtime_security_config(
            env="production",
            require_auth=True,
            jwt_secret="too-short-secret",
            cookie_secure=True,
            cors_origins=["https://clinic.example.org"],
        )

    # 3. Disabling auth in production -> refuses to start
    with pytest.raises(RuntimeError, match="RETINAGUARD_REQUIRE_AUTH"):
        validate_runtime_security_config(
            env="production",
            require_auth=False,
            jwt_secret=TEST_JWT_SECRET,
            cookie_secure=True,
            cors_origins=["https://clinic.example.org"],
        )

    # 4. Insecure cookie in production -> refuses to start
    with pytest.raises(RuntimeError, match="RETINAGUARD_COOKIE_SECURE"):
        validate_runtime_security_config(
            env="production",
            require_auth=True,
            jwt_secret=TEST_JWT_SECRET,
            cookie_secure=False,
            cors_origins=["https://clinic.example.org"],
        )

    # 5. Wildcard CORS with credentials -> refuses to start
    with pytest.raises(RuntimeError, match="Wildcard"):
        validate_runtime_security_config(
            env="production",
            require_auth=True,
            jwt_secret=TEST_JWT_SECRET,
            cookie_secure=True,
            cors_origins=["*"],
        )

    # 6. Invalid boolean env value -> fails safely instead of downgrading
    monkeypatch.setenv("RETINAGUARD_REQUIRE_AUTH", "maybe")
    with pytest.raises(RuntimeError, match="Invalid boolean"):
        parse_bool_env("RETINAGUARD_REQUIRE_AUTH", default=True)
    monkeypatch.delenv("RETINAGUARD_REQUIRE_AUTH", raising=False)

    # 7. Default require_auth when unset is True (unauthenticated /predict -> 401)
    #    and production app issues Secure + HttpOnly + SameSite=lax cookies
    monkeypatch.setenv("SUPABASE_URL", "https://prod-test.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-prod-service-role-key")
    db_file = tmp_path / "prod_default.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    prod_app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        env="production",
    )
    with TestClient(prod_app) as client:
        unauth = client.post(
            "/predict",
            files={"file": ("fundus.png", _make_png_bytes(), "image/png")},
        )
        assert unauth.status_code == 401

        _seed_hospital_and_admin(
            db_url,
            hospital_code="RG-CLINIC",
            hospital_name="RetinaGuard Clinical Center",
            admin_email="prod.admin1@rgclinic.example.com",
            admin_password="ProdAdminPass#2026",
        )
        login = client.post(
            "/auth/login",
            json={"email": "prod.admin1@rgclinic.example.com", "password": "ProdAdminPass#2026"},
        )
        assert login.status_code == 200
        cookie_hdr = login.headers.get("set-cookie", "").lower()
        assert "httponly" in cookie_hdr
        assert "secure" in cookie_hdr
        assert "samesite=lax" in cookie_hdr


def test_one_time_hospital_admin_bootstrap_cli_and_replay_block(tmp_path: Path) -> None:
    db_file = tmp_path / "bootstrap_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Short admin password (< 12 chars) rejected
    with pytest.raises(ValueError, match="at least 12"):
        bootstrap_first_hospital_admin(
            hospital_code="HOSP-INIT",
            hospital_name="Initial Clinical Hospital",
            email="boot.admin@example.org",
            full_name="Dr. Initial Admin",
            password="short",
            database_url=db_url,
        )

    # First provisioning succeeds
    hosp_id, admin_id = bootstrap_first_hospital_admin(
        hospital_code="HOSP-INIT",
        hospital_name="Initial Clinical Hospital",
        email="boot.admin@example.org",
        full_name="Dr. Initial Admin",
        password="BootstrapAdmin#2026!",
        database_url=db_url,
    )
    assert hosp_id and admin_id

    # Re-running bootstrap for the same hospital MUST be refused
    with pytest.raises(BootstrapAlreadyCompletedError):
        bootstrap_first_hospital_admin(
            hospital_code="HOSP-INIT",
            hospital_name="Initial Clinical Hospital",
            email="boot.admin2@example.org",
            full_name="Dr. Second Admin",
            password="AnotherStrongPass#2026!",
            database_url=db_url,
        )

    # Bootstrapped admin can sign in and access admin endpoints
    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        env="test",
    )
    with TestClient(app) as client:
        login = client.post(
            "/auth/login",
            json={
                "email": "boot.admin@example.org",
                "password": "BootstrapAdmin#2026!",
            },
        )
        assert login.status_code == 200
        body = login.json()
        assert body["doctor"]["role"] == "hospital_admin"
        assert body["doctor"]["status"] == "active"
        assert body["doctor"]["hospital_code"] == "HOSP-INIT"
