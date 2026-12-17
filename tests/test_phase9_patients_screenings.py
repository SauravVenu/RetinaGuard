"""Phase 9 Step B: Patient management, screening persistence, tenant isolation, and migration tests."""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from sqlalchemy import inspect

from backend.bootstrap_admin import bootstrap_first_hospital_admin
from backend.db import create_db_engine
from backend.main import create_app


TEST_JWT_SECRET = "test-only-retinaguard-phase9-stepb-secret-0123456789"


def _make_synthetic_png() -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[12:52, 12:52] = [175, 110, 70]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _create_stepb_app(tmp_path: Path):
    db_file = tmp_path / "phase9_stepb.db"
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


def _login_bearer(client: TestClient, *, hospital_id: str, password: str, hospital_code: str) -> str:
    resp = client.post(
        "/auth/login",
        json={
            "hospital_id": hospital_id,
            "password": password,
            "hospital_code": hospital_code,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_alembic_0002_patients_and_screenings_migration_sqlite_and_postgres_ddl(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_stepb.db"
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
    tables = set(inspect(engine).get_table_names())
    assert {"hospitals", "doctors", "revoked_tokens", "patients", "screening_records"}.issubset(
        tables
    )
    engine.dispose()

    down_one = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0001_initial_auth"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down_one.returncode == 0, f"alembic downgrade 0001 failed: {down_one.stderr}"

    engine_mid = create_db_engine(sqlite_url)
    tables_mid = set(inspect(engine_mid).get_table_names())
    assert "patients" not in tables_mid
    assert "screening_records" not in tables_mid
    assert {"hospitals", "doctors", "revoked_tokens"}.issubset(tables_mid)
    engine_mid.dispose()

    # Offline PostgreSQL DDL verification (does NOT claim live PostgreSQL/RLS testing)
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
    assert "CREATE TABLE patients" in pg_sql.stdout
    assert "CREATE TABLE screening_records" in pg_sql.stdout


def test_patient_crud_validation_search_and_unauthorized_rejection(tmp_path: Path) -> None:
    app, db_url = _create_stepb_app(tmp_path)

    with TestClient(app) as client:
        # Unauthenticated access rejected with 401
        assert client.get("/patients").status_code == 401
        assert client.post(
            "/patients",
            json={"hospital_patient_id": "MRN-001", "full_name": "Synthetic Patient"},
        ).status_code == 401
        assert client.get("/screenings").status_code == 401

        # Bootstrap Hospital A admin and approve a doctor
        bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="RetinaGuard Clinical Center",
            login_id="ADMIN-A",
            full_name="Dr. Admin A",
            password="AdminPasswordA#2026!",
            database_url=db_url,
        )
        admin_token = _login_bearer(
            client, hospital_id="ADMIN-A", password="AdminPasswordA#2026!", hospital_code="RG-CLINIC"
        )
        reg = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Priya Menon",
                "hospital_id": "DR-MENON-01",
                "password": "DoctorPassword#2026",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert reg.status_code == 201
        doc_id = reg.json()["doctor"]["id"]
        assert (
            client.post(
                f"/auth/admin/doctors/{doc_id}/approve",
                headers={"Authorization": f"Bearer {admin_token}"},
            ).status_code
            == 200
        )

        doc_token = _login_bearer(
            client,
            hospital_id="DR-MENON-01",
            password="DoctorPassword#2026",
            hospital_code="RG-CLINIC",
        )
        headers = {"Authorization": f"Bearer {doc_token}"}

        # Input validation checks
        assert (
            client.post(
                "/patients",
                headers=headers,
                json={"hospital_patient_id": "MRN-BAD-AGE", "full_name": "Test Patient", "age": 150},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/patients",
                headers=headers,
                json={"hospital_patient_id": "MRN-BAD-SEX", "full_name": "Test Patient", "sex": "Unknown"},
            ).status_code
            == 422
        )

        # Create synthetic patient -> 201
        created = client.post(
            "/patients",
            headers=headers,
            json={
                "hospital_patient_id": "SYN-MRN-1001",
                "full_name": "Synthetic Patient Alpha",
                "age": 54,
                "sex": "Female",
            },
        )
        assert created.status_code == 201
        pat = created.json()
        assert pat["hospital_patient_id"] == "SYN-MRN-1001"
        assert pat["full_name"] == "Synthetic Patient Alpha"
        assert pat["created_by_doctor_id"] == doc_id
        assert pat["screening_count"] == 0

        # Duplicate MRN in same hospital -> 409
        dup = client.post(
            "/patients",
            headers=headers,
            json={
                "hospital_patient_id": "SYN-MRN-1001",
                "full_name": "Duplicate Patient",
            },
        )
        assert dup.status_code == 409

        # Retrieve by ID
        fetched = client.get(f"/patients/{pat['id']}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["id"] == pat["id"]

        # Search by MRN and by name
        by_mrn = client.get("/patients", params={"q": "MRN-1001"}, headers=headers)
        assert by_mrn.status_code == 200
        assert len(by_mrn.json()) == 1
        assert by_mrn.json()[0]["id"] == pat["id"]

        by_name = client.get("/patients", params={"q": "Alpha"}, headers=headers)
        assert by_name.status_code == 200
        assert len(by_name.json()) == 1

        # Update patient details
        updated = client.patch(
            f"/patients/{pat['id']}",
            headers=headers,
            json={"full_name": "Synthetic Patient Alpha Updated", "age": 55},
        )
        assert updated.status_code == 200
        assert updated.json()["full_name"] == "Synthetic Patient Alpha Updated"
        assert updated.json()["age"] == 55


def test_screening_persistence_predict_integration_and_hospital_isolation(tmp_path: Path) -> None:
    app, db_url = _create_stepb_app(tmp_path)
    png_bytes = _make_synthetic_png()

    with TestClient(app) as client:
        # Provision two separate hospitals (Hospital A and Hospital B)
        hosp_a_id, _ = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-ALPHA",
            full_name="Admin Alpha",
            password="AdminAlphaPass#2026!",
            database_url=db_url,
        )
        hosp_b_id, _ = bootstrap_first_hospital_admin(
            hospital_code="HOSP-BETA",
            hospital_name="Hospital Beta",
            login_id="ADMIN-BETA",
            full_name="Admin Beta",
            password="AdminBetaPass#2026!",
            database_url=db_url,
        )
        assert hosp_a_id != hosp_b_id

        token_a = _login_bearer(
            client, hospital_id="ADMIN-ALPHA", password="AdminAlphaPass#2026!", hospital_code="RG-CLINIC"
        )
        token_b = _login_bearer(
            client, hospital_id="ADMIN-BETA", password="AdminBetaPass#2026!", hospital_code="HOSP-BETA"
        )
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        # Both hospitals can register the same MRN string independently
        pat_a = client.post(
            "/patients",
            headers=headers_a,
            json={"hospital_patient_id": "MRN-SHARED-01", "full_name": "Synthetic Patient A", "age": 60},
        ).json()
        pat_b = client.post(
            "/patients",
            headers=headers_b,
            json={"hospital_patient_id": "MRN-SHARED-01", "full_name": "Synthetic Patient B", "age": 48},
        ).json()
        assert pat_a["hospital_id"] == hosp_a_id
        assert pat_b["hospital_id"] == hosp_b_id

        # Run /predict linked to Hospital A's patient -> auto-persists ScreeningRecord
        pred = client.post(
            "/predict",
            params={"patient_id": pat_a["id"], "eye": "Left Eye (OS)", "include_gradcam": "true"},
            headers=headers_a,
            files={"file": ("synthetic_eye.png", png_bytes, "image/png")},
        )
        assert pred.status_code == 200, pred.text
        pred_body = pred.json()
        assert pred_body["screening_record_id"] is not None
        assert pred_body["screening_reference_id"].startswith("RG-")
        screening_id = pred_body["screening_record_id"]

        # Hospital A retrieves the persisted screening record & updates note/review state
        fetched = client.get(f"/screenings/{screening_id}", headers=headers_a)
        assert fetched.status_code == 200
        rec = fetched.json()
        assert rec["patient_id"] == pat_a["id"]
        assert rec["hospital_id"] == hosp_a_id
        assert rec["eye"] == "Left Eye (OS)"
        assert len(rec["probabilities"]) == 5
        assert rec["gradcam_storage_ref"] == (
            f"hospitals/{hosp_a_id}/patients/{pat_a['id']}/screenings/{screening_id}/gradcam.png"
        )
        assert not rec["gradcam_storage_ref"].startswith("data:")  # no raw image binary stored

        # Reject public URLs and base64 data URIs in storage_ref fields
        bad_url = client.patch(
            f"/screenings/{screening_id}",
            headers=headers_a,
            json={"gradcam_storage_ref": "https://public.example.com/image.png"},
        )
        assert bad_url.status_code == 422
        bad_data_uri = client.patch(
            f"/screenings/{screening_id}",
            headers=headers_a,
            json={"gradcam_storage_ref": "data:image/png;base64,AAAA"},
        )
        assert bad_data_uri.status_code == 422

        # Accept valid private storage path reference and clinician review update
        patched = client.patch(
            f"/screenings/{screening_id}",
            headers=headers_a,
            json={
                "doctor_note": "Recommend follow-up dilated fundus exam.",
                "clinician_reviewed": True,
                "gradcam_storage_ref": f"hospitals/{hosp_a_id}/screenings/{screening_id}/gradcam.png",
            },
        )
        assert patched.status_code == 200
        assert patched.json()["clinician_reviewed"] is True
        assert patched.json()["status"] == "reviewed"
        assert patched.json()["clinician_reviewed_at"] is not None

        # Patient screenings endpoint returns the persisted record
        pat_screenings = client.get(f"/patients/{pat_a['id']}/screenings", headers=headers_a)
        assert pat_screenings.status_code == 200
        assert len(pat_screenings.json()) == 1
        assert pat_screenings.json()[0]["id"] == screening_id

        # STRICT HOSPITAL-LEVEL TENANT ISOLATION (IDOR prevention):
        # Hospital B MUST NOT access, update, or link to Hospital A's patient or screening
        assert client.get(f"/patients/{pat_a['id']}", headers=headers_b).status_code == 404
        assert (
            client.patch(
                f"/patients/{pat_a['id']}", headers=headers_b, json={"full_name": "Tampered"}
            ).status_code
            == 404
        )
        assert client.get(f"/patients/{pat_a['id']}/screenings", headers=headers_b).status_code == 404
        assert client.get(f"/screenings/{screening_id}", headers=headers_b).status_code == 404
        assert (
            client.patch(
                f"/screenings/{screening_id}", headers=headers_b, json={"doctor_note": "Tampered"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/predict",
                params={"patient_id": pat_a["id"]},
                headers=headers_b,
                files={"file": ("synthetic_eye.png", png_bytes, "image/png")},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/screenings",
                headers=headers_b,
                json={
                    "patient_id": pat_a["id"],
                    "predicted_grade": 0,
                    "predicted_label": "No DR",
                    "confidence": 0.9,
                    "probabilities": [
                        {"grade": i, "label": lbl, "probability": 0.9 if i == 0 else 0.025}
                        for i, lbl in enumerate(
                            ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
                        )
                    ],
                    "model_architecture": "efficientnet_b0",
                },
            ).status_code
            == 404
        )
        # Hospital B's listings only contain Hospital B's own patient and 0 screenings
        list_b_patients = client.get("/patients", headers=headers_b).json()
        assert [p["id"] for p in list_b_patients] == [pat_b["id"]]
        list_b_screenings = client.get("/screenings", headers=headers_b).json()
        assert list_b_screenings == []



def _valid_probs(grade: int = 0, conf: float = 0.9) -> list[dict]:
    labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
    rem = round((1.0 - conf) / 4.0, 6)
    return [
        {"grade": i, "label": labels[i], "probability": conf if i == grade else rem}
        for i in range(5)
    ]


def test_schema_extra_forbid_prediction_consistency_and_review_state_guards(
    tmp_path: Path,
) -> None:
    app, db_url = _create_stepb_app(tmp_path)

    with TestClient(app) as client:
        hosp_a_id, _ = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-REM-1",
            full_name="Admin Rem",
            password="AdminRemPass#2026!",
            database_url=db_url,
        )
        token = _login_bearer(
            client, hospital_id="ADMIN-REM-1", password="AdminRemPass#2026!", hospital_code="RG-CLINIC"
        )
        headers = {"Authorization": f"Bearer {token}"}

        # 1. Extra/protected fields rejected with 422 on patient create
        assert (
            client.post(
                "/patients",
                headers=headers,
                json={
                    "hospital_patient_id": "MRN-EXT-1",
                    "full_name": "Synthetic Extra",
                    "hospital_id": "forged-hospital-id",
                },
            ).status_code
            == 422
        )

        pat = client.post(
            "/patients",
            headers=headers,
            json={"hospital_patient_id": "MRN-EXT-1", "full_name": "Synthetic Valid"},
        ).json()

        # Extra/protected field rejected on patient PATCH
        assert (
            client.patch(
                f"/patients/{pat['id']}",
                headers=headers,
                json={"full_name": "Valid Name", "created_by_doctor_id": "forged"},
            ).status_code
            == 422
        )

        # 2. Exact MRN lookup is case-sensitive and returns exact match
        exact_hit = client.get("/patients", params={"exact_mrn": "MRN-EXT-1"}, headers=headers)
        assert exact_hit.status_code == 200
        assert [p["id"] for p in exact_hit.json()] == [pat["id"]]
        exact_miss = client.get("/patients", params={"exact_mrn": "mrn-ext-1"}, headers=headers)
        assert exact_miss.status_code == 200
        assert exact_miss.json() == []

        # 3. Prediction consistency checks on POST /screenings
        base_payload = {
            "patient_id": pat["id"],
            "predicted_grade": 0,
            "predicted_label": "No DR",
            "confidence": 0.9,
            "probabilities": _valid_probs(0, 0.9),
            "model_architecture": "efficientnet_b0",
        }

        # Extra protected field rejected
        assert (
            client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "doctor_id": "forged-doc"},
            ).status_code
            == 422
        )
        # Duplicate grades rejected
        dup_grades = [{"grade": 0, "label": "No DR", "probability": 0.2} for _ in range(5)]
        assert (
            client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "probabilities": dup_grades, "confidence": 0.2},
            ).status_code
            == 422
        )
        # Probability sum != 1.0 rejected
        bad_sum = _valid_probs(0, 0.9)
        bad_sum[0]["probability"] = 0.5
        assert (
            client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "probabilities": bad_sum, "confidence": 0.5},
            ).status_code
            == 422
        )
        # Grade/label mismatch rejected
        assert (
            client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "predicted_label": "Proliferative DR"},
            ).status_code
            == 422
        )
        # Confidence mismatch rejected
        assert (
            client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "confidence": 0.4},
            ).status_code
            == 422
        )

        # 4. Private storage ref validation: traversal, encoded traversal, cross-hospital prefix
        bad_refs = [
            f"hospitals/{hosp_a_id}/../other/gradcam.png",
            f"hospitals/{hosp_a_id}/%2e%2e/other/gradcam.png",
            f"/hospitals/{hosp_a_id}/screenings/s1/gradcam.png",
            f"hospitals\\{hosp_a_id}\\screenings\\s1\\gradcam.png",
            "hospitals/other-hospital-uuid/screenings/s1/gradcam.png",
            "https://evil.example/img.png",
            "data:image/png;base64,AAAA",
        ]
        for ref in bad_refs:
            r = client.post(
                "/screenings",
                headers=headers,
                json={**base_payload, "gradcam_storage_ref": ref},
            )
            assert r.status_code == 422, f"Expected 422 for ref={ref}, got {r.status_code}"

        # Valid screening creation succeeds
        created = client.post(
            "/screenings",
            headers=headers,
            json={
                **base_payload,
                "gradcam_storage_ref": f"hospitals/{hosp_a_id}/screenings/s1/gradcam.png",
            },
        )
        assert created.status_code == 201, created.text
        sc_id = created.json()["id"]

        # 5. Extra protected field rejected on PATCH /screenings/{id}
        assert (
            client.patch(
                f"/screenings/{sc_id}",
                headers=headers,
                json={"predicted_grade": 4},
            ).status_code
            == 422
        )

        # 6. Contradictory review/status transitions rejected with 422
        assert (
            client.patch(
                f"/screenings/{sc_id}",
                headers=headers,
                json={"clinician_reviewed": False, "status": "reviewed"},
            ).status_code
            == 422
        )
        assert (
            client.patch(
                f"/screenings/{sc_id}",
                headers=headers,
                json={"clinician_reviewed": True, "status": "completed"},
            ).status_code
            == 422
        )

        # Valid review -> reverse review clears timestamp and restores 'completed'
        rev = client.patch(
            f"/screenings/{sc_id}",
            headers=headers,
            json={"clinician_reviewed": True},
        )
        assert rev.status_code == 200
        assert rev.json()["status"] == "reviewed"
        assert rev.json()["clinician_reviewed_at"] is not None

        unrev = client.patch(
            f"/screenings/{sc_id}",
            headers=headers,
            json={"clinician_reviewed": False},
        )
        assert unrev.status_code == 200
        assert unrev.json()["status"] == "completed"
        assert unrev.json()["clinician_reviewed"] is False
        assert unrev.json()["clinician_reviewed_at"] is None


def test_csrf_pending_disabled_doctors_reference_retry_and_predict_rollback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from sqlalchemy import func, select
    from sqlalchemy.exc import IntegrityError
    from backend.auth import CSRF_HEADER_EXPECTED, CSRF_HEADER_NAME
    from backend.db import create_session_factory
    from backend.models import ScreeningRecord
    import backend.main as backend_main
    import backend.routes.screenings as screenings_mod

    app, db_url = _create_stepb_app(tmp_path)
    png_bytes = _make_synthetic_png()

    with TestClient(app) as client:
        bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-CSRF",
            full_name="Admin CSRF",
            password="AdminCsrfPass#2026!",
            database_url=db_url,
        )

        # Cookie-authenticated session
        login_resp = client.post(
            "/auth/login",
            json={
                "hospital_id": "ADMIN-CSRF",
                "password": "AdminCsrfPass#2026!",
                "hospital_code": "RG-CLINIC",
            },
        )
        assert login_resp.status_code == 200
        admin_token = login_resp.json()["access_token"]
        csrf_hdr = {CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED}

        # 1. Cookie-authenticated mutations without CSRF header MUST fail with 403
        assert (
            client.post(
                "/patients",
                json={"hospital_patient_id": "MRN-CSRF-1", "full_name": "CSRF Patient"},
            ).status_code
            == 403
        )
        pat_ok = client.post(
            "/patients",
            headers=csrf_hdr,
            json={"hospital_patient_id": "MRN-CSRF-1", "full_name": "CSRF Patient"},
        )
        assert pat_ok.status_code == 201
        pat_id = pat_ok.json()["id"]

        assert (
            client.patch(f"/patients/{pat_id}", json={"full_name": "No CSRF"}).status_code == 403
        )
        assert (
            client.post(
                "/screenings",
                json={
                    "patient_id": pat_id,
                    "predicted_grade": 0,
                    "predicted_label": "No DR",
                    "confidence": 0.9,
                    "probabilities": _valid_probs(0, 0.9),
                    "model_architecture": "efficientnet_b0",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/predict",
                params={"patient_id": pat_id},
                files={"file": ("eye.png", png_bytes, "image/png")},
            ).status_code
            == 403
        )

        # 2. Pending and disabled doctors rejected (403) on /patients and /screenings
        reg = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Pending Doc",
                "hospital_id": "DR-PEND-1",
                "password": "PendingPassword#1",
                "hospital_code": "RG-CLINIC",
            },
        )
        doc_id = reg.json()["doctor"]["id"]
        # Approve, login, then disable -> token rejected with 403
        client.post(
            f"/auth/admin/doctors/{doc_id}/approve",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        doc_token = _login_bearer(
            client, hospital_id="DR-PEND-1", password="PendingPassword#1", hospital_code="RG-CLINIC"
        )
        client.post(
            f"/auth/admin/doctors/{doc_id}/disable",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert (
            client.get("/patients", headers={"Authorization": f"Bearer {doc_token}"}).status_code
            == 403
        )
        assert (
            client.get("/screenings", headers={"Authorization": f"Bearer {doc_token}"}).status_code
            == 403
        )

        # 3. Reference ID collision retry: force first reference_id to collide, second succeeds
        first = client.post(
            "/screenings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "patient_id": pat_id,
                "predicted_grade": 0,
                "predicted_label": "No DR",
                "confidence": 0.9,
                "probabilities": _valid_probs(0, 0.9),
                "model_architecture": "efficientnet_b0",
            },
        )
        assert first.status_code == 201
        existing_ref = first.json()["reference_id"]

        refs = iter([existing_ref, "RG-20261217-UNIQUE123456"])
        monkeypatch.setattr(screenings_mod, "generate_screening_reference", lambda: next(refs))
        second = client.post(
            "/screenings",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "patient_id": pat_id,
                "predicted_grade": 0,
                "predicted_label": "No DR",
                "confidence": 0.9,
                "probabilities": _valid_probs(0, 0.9),
                "model_architecture": "efficientnet_b0",
            },
        )
        assert second.status_code == 201
        assert second.json()["reference_id"] == "RG-20261217-UNIQUE123456"

        # 4. Simulated persistence failure in /predict rolls back and returns safe 500
        def _fail_persist(*args, **kwargs):
            raise IntegrityError("INSERT", {}, Exception("internal_db_secret_column"))

        monkeypatch.setattr(backend_main, "create_screening_from_prediction", _fail_persist)
        pred_fail = client.post(
            "/predict",
            params={"patient_id": pat_id},
            headers={"Authorization": f"Bearer {admin_token}"},
            files={"file": ("eye.png", png_bytes, "image/png")},
        )
        assert pred_fail.status_code == 500
        assert pred_fail.json()["detail"] == "Failed to persist screening record."
        assert "internal_db_secret_column" not in pred_fail.text

        # Confirm exactly 2 screenings exist (no partial 3rd record)
        engine = create_db_engine(db_url)
        with create_session_factory(engine)() as db:
            count = db.execute(select(func.count(ScreeningRecord.id))).scalar_one()
            assert count == 2
        engine.dispose()
