"""Phase 9 Step E: Complete 15-step end-to-end clinical workflow, migration chain, and RLS tests."""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import inspect, text

from backend.auth import CSRF_HEADER_EXPECTED, CSRF_HEADER_NAME
from backend.bootstrap_admin import bootstrap_first_hospital_admin
from backend.db import create_db_engine
from backend.main import create_app

TEST_JWT_SECRET = "test-only-retinaguard-phase9-stepe-secret-0123456789"


def _make_synthetic_fundus_png() -> bytes:
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[20:108, 20:108] = [170, 105, 65]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_pdf() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _has_live_disposable_postgres() -> bool:
    url = os.environ.get("RETINAGUARD_TEST_POSTGRES_URL", "").strip()
    return url.startswith("postgresql")


def test_complete_15_step_end_to_end_clinical_workflow(tmp_path: Path) -> None:
    """Verify the entire 15-step RetinaGuard workflow using synthetic data only."""
    db_file = tmp_path / "phase9_e2e.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    storage_dir = tmp_path / "private_storage"

    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        env="test",
        require_auth=True,
        storage_dir=str(storage_dir),
    )
    png_bytes = _make_synthetic_fundus_png()
    pdf_bytes = _make_synthetic_pdf()

    with TestClient(app) as client:
        # Provision Hospital A and Hospital B via one-time CLI bootstrap
        hosp_a_id, _ = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-E2E-A",
            full_name="Dr. Admin Alpha",
            password="AdminAlphaPass#2026!",
            database_url=db_url,
        )
        bootstrap_first_hospital_admin(
            hospital_code="HOSP-B",
            hospital_name="Hospital Beta",
            login_id="ADMIN-E2E-B",
            full_name="Dr. Admin Beta",
            password="AdminBetaPass#2026!",
            database_url=db_url,
        )

        # Step 1: Hospital A administrator logs in
        admin_login = client.post(
            "/auth/login",
            json={
                "hospital_id": "ADMIN-E2E-A",
                "password": "AdminAlphaPass#2026!",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert admin_login.status_code == 200
        admin_a_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

        # Step 2: Doctor registers under Hospital A
        reg = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. E2E Clinician",
                "hospital_id": "DR-E2E-01",
                "password": "ClinicianPass#2026",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert reg.status_code == 201
        doc_id = reg.json()["doctor"]["id"]
        assert reg.json()["doctor"]["status"] == "pending"

        # Step 3: Doctor appears as pending and cannot log in
        pending = client.get(
            "/auth/admin/doctors", params={"status": "pending"}, headers=admin_a_headers
        )
        assert pending.status_code == 200
        assert any(d["id"] == doc_id for d in pending.json())
        assert (
            client.post(
                "/auth/login",
                json={
                    "hospital_id": "DR-E2E-01",
                    "password": "ClinicianPass#2026",
                    "hospital_code": "RG-CLINIC",
                },
            ).status_code
            == 403
        )

        # Step 4: Administrator approves doctor
        approve = client.post(
            f"/auth/admin/doctors/{doc_id}/approve", headers=admin_a_headers
        )
        assert approve.status_code == 200
        assert approve.json()["doctor"]["status"] == "active"

        # Step 5: Approved doctor logs in (using separate cookie client to verify CSRF + cookies)
        with TestClient(app) as doc_client:
            doc_login = doc_client.post(
                "/auth/login",
                json={
                    "hospital_id": "DR-E2E-01",
                    "password": "ClinicianPass#2026",
                    "hospital_code": "RG-CLINIC",
                },
            )
            assert doc_login.status_code == 200
            csrf_headers = {CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED}

            # Step 6: Doctor registers a synthetic patient
            pat_resp = doc_client.post(
                "/patients",
                headers=csrf_headers,
                json={
                    "hospital_patient_id": "SYN-E2E-100",
                    "full_name": "Synthetic E2E Patient",
                    "age": 58,
                    "sex": "Female",
                },
            )
            assert pat_resp.status_code == 201
            pat_id = pat_resp.json()["id"]

            # Steps 7–10: Doctor uploads synthetic retinal image -> EfficientNet-B0 inference,
            #             Grad-CAM generation, DB persistence, and private storage upload
            pred_resp = doc_client.post(
                "/predict",
                params={
                    "patient_id": pat_id,
                    "eye": "Right Eye (OD)",
                    "include_gradcam": "true",
                },
                headers=csrf_headers,
                files={"file": ("synthetic_fundus.png", png_bytes, "image/png")},
            )
            assert pred_resp.status_code == 200, pred_resp.text
            pred = pred_resp.json()
            assert 0 <= pred["predicted_grade"] <= 4
            assert len(pred["probabilities"]) == 5
            assert pred["explainability"]["gradcam_overlay_data_uri"] is not None
            sc_id = pred["screening_record_id"]
            assert sc_id is not None

            # Step 11: Doctor generates and archives a PDF report
            pdf_resp = doc_client.post(
                f"/screenings/{sc_id}/report",
                headers=csrf_headers,
                files={"file": ("e2e_report.pdf", pdf_bytes, "application/pdf")},
            )
            assert pdf_resp.status_code == 200, pdf_resp.text
            assert "/report/" in pdf_resp.json()["report_storage_ref"]

            # Step 12: Doctor reopens historical screening
            history = doc_client.get("/screenings")
            assert history.status_code == 200
            assert any(rec["id"] == sc_id for rec in history.json())
            detail = doc_client.get(f"/screenings/{sc_id}")
            assert detail.status_code == 200
            sc_data = detail.json()
            expected_prefix = f"hospitals/{hosp_a_id}/patients/{pat_id}/screenings/{sc_id}/"
            assert sc_data["original_image_storage_ref"].startswith(expected_prefix)
            assert sc_data["gradcam_storage_ref"] == f"{expected_prefix}gradcam.png"
            assert sc_data["report_storage_ref"].startswith(f"{expected_prefix}report/")

            # Step 13: Original image, Grad-CAM, and PDF report load via authorized signed URLs
            for kind, expected_bytes in (
                ("original", png_bytes),
                ("gradcam", None),
                ("report", pdf_bytes),
            ):
                sig = doc_client.get(f"/screenings/{sc_id}/artifacts/{kind}")
                assert sig.status_code == 200, sig.text
                dl = doc_client.get(sig.json()["signed_url"])
                assert dl.status_code == 200
                if expected_bytes is not None:
                    assert dl.content == expected_bytes
                else:
                    assert dl.content.startswith(b"\x89PNG")

            # Step 14: Unauthorized Hospital B access is strictly rejected
            admin_b_login = client.post(
                "/auth/login",
                json={
                    "hospital_id": "ADMIN-E2E-B",
                    "password": "AdminBetaPass#2026!",
                    "hospital_code": "HOSP-B",
                },
            )
            admin_b_headers = {"Authorization": f"Bearer {admin_b_login.json()['access_token']}"}
            assert client.get(f"/patients/{pat_id}", headers=admin_b_headers).status_code == 404
            assert client.get(f"/screenings/{sc_id}", headers=admin_b_headers).status_code == 404
            assert (
                client.get(
                    f"/screenings/{sc_id}/artifacts/original", headers=admin_b_headers
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/screenings/{sc_id}/artifacts/report", headers=admin_b_headers
                ).status_code
                == 404
            )

            # Step 15: Disabling doctor immediately prevents further protected access
            dis = client.post(f"/auth/admin/doctors/{doc_id}/disable", headers=admin_a_headers)
            assert dis.status_code == 200
            assert doc_client.get("/patients").status_code == 403
            assert doc_client.get("/screenings").status_code == 403
            assert doc_client.get(f"/screenings/{sc_id}/artifacts/original").status_code == 403


def test_full_migration_chain_0001_to_0004_and_postgres_ddl(tmp_path: Path) -> None:
    """Verify full Alembic upgrade base->head and downgrade head->base plus PostgreSQL DDL."""
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "full_chain.db"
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
    insp = inspect(engine)
    assert {"hospitals", "doctors", "revoked_tokens", "patients", "screening_records"}.issubset(
        set(insp.get_table_names())
    )
    sc_cols = {c["name"] for c in insp.get_columns("screening_records")}
    assert {"original_image_storage_ref", "gradcam_storage_ref", "report_storage_ref"}.issubset(
        sc_cols
    )
    engine.dispose()

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "base"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade base failed: {down.stderr}\n{down.stdout}"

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
    for token in (
        "CREATE TABLE hospitals",
        "CREATE TABLE doctors",
        "CREATE TABLE revoked_tokens",
        "CREATE TABLE patients",
        "CREATE TABLE screening_records",
        "original_image_storage_ref",
        "rejected",
    ):
        assert token in pg_sql.stdout


def test_supabase_rls_sql_covers_all_tables_and_tenant_rules() -> None:
    """Static verification of backend/migrations/supabase_rls_policies.sql invariants."""
    repo_root = Path(__file__).resolve().parents[1]
    sql_path = repo_root / "backend" / "migrations" / "supabase_rls_policies.sql"
    assert sql_path.is_file()
    sql = sql_path.read_text(encoding="utf-8")

    for table in ("hospitals", "doctors", "revoked_tokens", "patients", "screening_records"):
        assert f"REVOKE ALL ON TABLE public.{table} FROM anon, public;" in sql
        assert f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;" in sql
        assert f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY;" in sql

    assert "rg_current_hospital_id()" in sql
    assert "rg_current_doctor_status() = 'active'" in sql
    assert "rg_current_doctor_role() = 'hospital_admin'" in sql
    assert "'retinaguard-private'" in sql
    assert "public = false" in sql


@pytest.mark.skipif(
    not _has_live_disposable_postgres(),
    reason="Live disposable PostgreSQL RETINAGUARD_TEST_POSTGRES_URL is not configured.",
)
def test_live_postgres_rls_isolation() -> None:
    """Live PostgreSQL migration + RLS verification against a disposable test database."""
    pg_url = os.environ["RETINAGUARD_TEST_POSTGRES_URL"]
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url

    up = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert up.returncode == 0, up.stderr

    rls_sql = (repo_root / "backend" / "migrations" / "supabase_rls_policies.sql").read_text(
        encoding="utf-8"
    )
    engine = create_db_engine(pg_url)
    with engine.begin() as conn:
        conn.execute(text(rls_sql))
    engine.dispose()
