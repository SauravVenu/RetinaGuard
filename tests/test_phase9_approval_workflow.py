"""Phase 9 Step D: Hospital-admin doctor approval, rejection, state transitions, and migration tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient

from backend.bootstrap_admin import bootstrap_first_hospital_admin
from backend.main import create_app

TEST_JWT_SECRET = "test-only-retinaguard-phase9-stepd-secret-0123456789"


def _create_stepd_app(tmp_path: Path):
    db_file = tmp_path / "phase9_stepd.db"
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


def _login_bearer(client: TestClient, *, hospital_id: str, password: str, hospital_code: str = "") -> str:
    del hospital_code  # Hospital identity is derived from the authenticated Doctor ID record
    resp = client.post(
        "/auth/login",
        json={
            "doctor_id": hospital_id,
            "password": password,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_alembic_0004_rejected_status_migration_sqlite_and_postgres_ddl(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_stepd.db"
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

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0003_original_image_ref"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade 0003 failed: {down.stderr}"

    # Offline PostgreSQL DDL check (does not claim live Supabase/RLS verification)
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
    assert "rejected" in pg_sql.stdout


def test_hospital_admin_approval_rejection_transitions_and_isolation(tmp_path: Path) -> None:
    app, db_url = _create_stepd_app(tmp_path)

    with TestClient(app) as client:
        _, admin_a_id = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-D-A",
            full_name="Dr. Admin Alpha",
            password="AdminAlphaPass#2026!",
            database_url=db_url,
        )
        bootstrap_first_hospital_admin(
            hospital_code="HOSP-B",
            hospital_name="Hospital Beta",
            login_id="ADMIN-D-B",
            full_name="Dr. Admin Beta",
            password="AdminBetaPass#2026!",
            database_url=db_url,
        )

        # 1. Registration cannot supply privileged role or active status (422)
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Escalation",
                    "doctor_id": "DR-ESC-01",
                    "hospital_code": "RG-CLINIC",
                    "password": "DoctorPassword#1",
                    "role": "hospital_admin",
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Dr. Escalation",
                    "doctor_id": "DR-ESC-02",
                    "hospital_code": "RG-CLINIC",
                    "password": "DoctorPassword#1",
                    "status": "active",
                },
            ).status_code
            == 422
        )

        # 2. Two doctors register under Hospital A -> both start pending
        reg_ok = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Approved Candidate",
                "doctor_id": "DR-APP-01",
                "password": "DoctorPassword#1",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert reg_ok.status_code == 201
        doc_approve_id = reg_ok.json()["doctor"]["id"]
        assert reg_ok.json()["doctor"]["status"] == "pending"
        assert reg_ok.json()["doctor"]["role"] == "doctor"

        reg_rej = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Rejected Candidate",
                "doctor_id": "DR-REJ-01",
                "password": "DoctorPassword#1",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert reg_rej.status_code == 201
        doc_reject_id = reg_rej.json()["doctor"]["id"]

        # Pending doctor cannot log in (403)
        assert (
            client.post(
                "/auth/login",
                json={
                    "doctor_id": "DR-APP-01",
                    "password": "DoctorPassword#1",
                },
            ).status_code
            == 403
        )

        token_a = _login_bearer(
            client, hospital_id="ADMIN-D-A", password="AdminAlphaPass#2026!", hospital_code="RG-CLINIC"
        )
        token_b = _login_bearer(
            client, hospital_id="ADMIN-D-B", password="AdminBetaPass#2026!", hospital_code="HOSP-B"
        )
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        # 3. Hospital A admin lists pending doctors (scoped only to Hospital A); invalid status -> 422
        pending_a = client.get("/auth/admin/doctors", params={"status": "pending"}, headers=headers_a)
        assert pending_a.status_code == 200
        assert {d["id"] for d in pending_a.json()} == {doc_approve_id, doc_reject_id}
        assert (
            client.get("/auth/admin/doctors", params={"status": "invalid"}, headers=headers_a).status_code
            == 422
        )

        # Hospital B admin sees 0 pending doctors and cannot approve/reject Hospital A's doctors (404)
        pending_b = client.get("/auth/admin/doctors", params={"status": "pending"}, headers=headers_b)
        assert pending_b.status_code == 200
        assert pending_b.json() == []
        assert (
            client.post(f"/auth/admin/doctors/{doc_approve_id}/approve", headers=headers_b).status_code
            == 404
        )
        assert (
            client.post(f"/auth/admin/doctors/{doc_reject_id}/reject", headers=headers_b).status_code
            == 404
        )

        # 4. Self-approve and self-reject blocked (400)
        assert (
            client.post(f"/auth/admin/doctors/{admin_a_id}/approve", headers=headers_a).status_code == 400
        )
        assert (
            client.post(f"/auth/admin/doctors/{admin_a_id}/reject", headers=headers_a).status_code == 400
        )

        # 5. Approve DR-APP-01 -> can log in and access protected endpoints; cannot approve/reject again (409)
        app_resp = client.post(f"/auth/admin/doctors/{doc_approve_id}/approve", headers=headers_a)
        assert app_resp.status_code == 200
        assert app_resp.json()["doctor"]["status"] == "active"

        assert (
            client.post(f"/auth/admin/doctors/{doc_approve_id}/approve", headers=headers_a).status_code
            == 409
        )
        assert (
            client.post(f"/auth/admin/doctors/{doc_approve_id}/reject", headers=headers_a).status_code
            == 409
        )

        doc_token = _login_bearer(
            client, hospital_id="DR-APP-01", password="DoctorPassword#1", hospital_code="RG-CLINIC"
        )
        doc_headers = {"Authorization": f"Bearer {doc_token}"}
        assert client.get("/patients", params={"exact_mrn": "MRN-CHECK"}, headers=doc_headers).status_code == 200
        # Regular doctor cannot access admin endpoints (403)
        assert client.get("/auth/admin/doctors", headers=doc_headers).status_code == 403
        assert (
            client.post(f"/auth/admin/doctors/{doc_reject_id}/approve", headers=doc_headers).status_code
            == 403
        )

        # 6. Reject DR-REJ-01 -> cannot log in (403); invalid transitions rejected (409)
        rej_resp = client.post(f"/auth/admin/doctors/{doc_reject_id}/reject", headers=headers_a)
        assert rej_resp.status_code == 200
        assert rej_resp.json()["doctor"]["status"] == "rejected"

        assert (
            client.post(
                "/auth/login",
                json={
                    "doctor_id": "DR-REJ-01",
                    "password": "DoctorPassword#1",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(f"/auth/admin/doctors/{doc_reject_id}/approve", headers=headers_a).status_code
            == 409
        )
        assert (
            client.post(f"/auth/admin/doctors/{doc_reject_id}/disable", headers=headers_a).status_code
            == 409
        )

        # 7. Disabling an active doctor immediately blocks their existing JWT on next request (403)
        dis_resp = client.post(f"/auth/admin/doctors/{doc_approve_id}/disable", headers=headers_a)
        assert dis_resp.status_code == 200
        assert dis_resp.json()["doctor"]["status"] == "disabled"
        assert client.get("/patients", params={"exact_mrn": "MRN-CHECK"}, headers=doc_headers).status_code == 403
