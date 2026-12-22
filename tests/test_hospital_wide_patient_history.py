"""Hospital-wide patient history access with explicit Patient Hospital ID lookup tests."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from sqlalchemy import text

from backend.auth import CSRF_HEADER_EXPECTED, CSRF_HEADER_NAME
from backend.bootstrap_admin import bootstrap_first_hospital_admin
from backend.db import create_db_engine
from backend.main import create_app

TEST_JWT_SECRET = "test-only-retinaguard-hospital-history-secret-0123456789"


def _make_synthetic_png(color: tuple[int, int, int] = (175, 110, 70)) -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[12:52, 12:52] = list(color)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_pdf() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _create_app(tmp_path: Path):
    db_file = tmp_path / "hospital_history.db"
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


def _login_bearer(client: TestClient, *, doctor_id: str, password: str) -> str:
    resp = client.post("/auth/login", json={"doctor_id": doctor_id, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_hospital_wide_patient_history_explicit_lookup_attribution_and_isolation(
    tmp_path: Path,
) -> None:
    """Verify same-hospital shared patient history via explicit Hospital ID, attribution, and strict cross-hospital blocking."""
    app, db_url = _create_app(tmp_path)
    png_a = _make_synthetic_png((180, 120, 80))
    png_b = _make_synthetic_png((140, 95, 65))
    pdf_bytes = _make_synthetic_pdf()

    with TestClient(app) as client:
        # Provision Hospital A (ASTER) with admin SV1234, and Hospital B (BMH) with admin BMH-ADMIN
        hosp_a_id, sv_id = bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="SV1234",
            full_name="Dr. Sourav Venu",
            password="SvAdminPassword#2026!",
            database_url=db_url,
        )
        bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            login_id="BMH-ADMIN",
            full_name="Dr. BMH Admin",
            password="BmhAdminPassword#2026!",
            database_url=db_url,
        )

        sv_token = _login_bearer(client, doctor_id="SV1234", password="SvAdminPassword#2026!")
        sv_headers = {"Authorization": f"Bearer {sv_token}"}

        bmh_token = _login_bearer(client, doctor_id="BMH-ADMIN", password="BmhAdminPassword#2026!")
        bmh_headers = {"Authorization": f"Bearer {bmh_token}"}

        # Register and approve second doctor AB1234 in the SAME hospital (ASTER)
        reg_ab = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Ananya Bhat",
                "doctor_id": "AB1234",
                "hospital_code": "ASTER",
                "password": "AbDoctorPassword#2026",
            },
        )
        assert reg_ab.status_code == 201, reg_ab.text
        ab_id = reg_ab.json()["doctor"]["id"]
        assert (
            client.post(f"/auth/admin/doctors/{ab_id}/approve", headers=sv_headers).status_code
            == 200
        )

        ab_token = _login_bearer(client, doctor_id="AB1234", password="AbDoctorPassword#2026")
        ab_headers = {"Authorization": f"Bearer {ab_token}"}

        # 1. Explicit Patient Hospital ID is REQUIRED: unscoped listing is rejected (400)
        assert client.get("/patients", headers=sv_headers).status_code == 400
        assert client.get("/patients", headers=ab_headers).status_code == 400
        assert client.get("/screenings", headers=sv_headers).status_code == 400
        assert client.get("/screenings", headers=ab_headers).status_code == 400

        # Unauthenticated requests are rejected (401) on a fresh client without session cookies
        with TestClient(app) as unauth_client:
            assert (
                unauth_client.get(
                    "/patients/lookup", params={"hospital_patient_id": "123456"}
                ).status_code
                == 401
            )
            assert unauth_client.get("/patients", params={"exact_mrn": "123456"}).status_code == 401
            assert unauth_client.get("/screenings", params={"patient_id": "any-id"}).status_code == 401

        # 2. SV1234 registers patient 123456 and performs screening #1 (via /predict)
        pat_resp = client.post(
            "/patients",
            headers=sv_headers,
            json={
                "hospital_patient_id": "123456",
                "full_name": "Synthetic Patient One",
                "age": 56,
                "sex": "Male",
            },
        )
        assert pat_resp.status_code == 201, pat_resp.text
        patient_uuid = pat_resp.json()["id"]

        pred_sv = client.post(
            "/predict",
            params={"patient_id": patient_uuid, "eye": "Right Eye (OD)", "include_gradcam": "true"},
            headers=sv_headers,
            files={"file": ("sv_eye.png", png_a, "image/png")},
        )
        assert pred_sv.status_code == 200, pred_sv.text
        sc_sv_id = pred_sv.json()["screening_record_id"]
        assert sc_sv_id is not None

        # SV1234 uploads a PDF report for screening #1
        up_pdf = client.post(
            f"/screenings/{sc_sv_id}/report",
            headers=sv_headers,
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_pdf.status_code == 200, up_pdf.text

        # SV1234 looks up patient 123456 and sees their own screening attributed to SV1234
        sv_lookup = client.get(
            "/patients/lookup", params={"hospital_patient_id": "123456"}, headers=sv_headers
        )
        assert sv_lookup.status_code == 200
        assert sv_lookup.json()["id"] == patient_uuid
        sv_hist = client.get(f"/patients/{patient_uuid}/screenings", headers=sv_headers).json()
        assert len(sv_hist) == 1
        assert sv_hist[0]["id"] == sc_sv_id
        assert sv_hist[0]["doctor_id"] == sv_id
        assert sv_hist[0]["doctor_name"] == "Dr. Sourav Venu"
        assert sv_hist[0]["doctor_login_id"] == "SV1234"

        # 3. Partial Patient ID does NOT match (exact match required)
        assert (
            client.get(
                "/patients/lookup", params={"hospital_patient_id": "12345"}, headers=ab_headers
            ).status_code
            == 404
        )
        assert (
            client.get("/patients", params={"exact_mrn": "12345"}, headers=ab_headers).json() == []
        )

        # 4. AB1234 (same hospital) enters exact Patient Hospital ID 123456 -> retrieves patient + SV1234's screening
        ab_lookup = client.get(
            "/patients/lookup", params={"hospital_patient_id": "123456"}, headers=ab_headers
        )
        assert ab_lookup.status_code == 200
        assert ab_lookup.json()["id"] == patient_uuid
        assert ab_lookup.json()["screening_count"] == 1

        ab_hist_before = client.get(f"/patients/{patient_uuid}/screenings", headers=ab_headers)
        assert ab_hist_before.status_code == 200
        assert len(ab_hist_before.json()) == 1
        assert ab_hist_before.json()[0]["id"] == sc_sv_id
        assert ab_hist_before.json()[0]["doctor_id"] == sv_id
        assert ab_hist_before.json()[0]["doctor_name"] == "Dr. Sourav Venu"
        assert ab_hist_before.json()[0]["doctor_login_id"] == "SV1234"

        # AB1234 can review SV1234's screening details and artifacts (same hospital)
        assert client.get(f"/screenings/{sc_sv_id}", headers=ab_headers).status_code == 200
        for kind in ("original", "gradcam", "report"):
            sig = client.get(f"/screenings/{sc_sv_id}/artifacts/{kind}", headers=ab_headers)
            assert sig.status_code == 200, sig.text

        # Updating a note by AB1234 preserves SV1234 as the original performing doctor
        note_upd = client.patch(
            f"/screenings/{sc_sv_id}",
            headers=ab_headers,
            json={"doctor_note": "Reviewed prior baseline before follow-up."},
        )
        assert note_upd.status_code == 200
        assert note_upd.json()["doctor_id"] == sv_id
        assert note_upd.json()["doctor_login_id"] == "SV1234"

        # 5. AB1234 performs screening #2 for the SAME patient 123456
        pred_ab = client.post(
            "/predict",
            params={"patient_id": patient_uuid, "eye": "Left Eye (OS)", "include_gradcam": "true"},
            headers=ab_headers,
            files={"file": ("ab_eye.png", png_b, "image/png")},
        )
        assert pred_ab.status_code == 200, pred_ab.text
        sc_ab_id = pred_ab.json()["screening_record_id"]
        assert sc_ab_id is not None and sc_ab_id != sc_sv_id

        # Both SV1234 and AB1234 now see BOTH screenings with accurate performing-doctor attribution
        for hdrs in (sv_headers, ab_headers):
            hist = client.get(
                "/screenings", params={"patient_id": patient_uuid}, headers=hdrs
            ).json()
            assert len(hist) == 2
            by_id = {item["id"]: item for item in hist}
            assert by_id[sc_sv_id]["doctor_id"] == sv_id
            assert by_id[sc_sv_id]["doctor_login_id"] == "SV1234"
            assert by_id[sc_ab_id]["doctor_id"] == ab_id
            assert by_id[sc_ab_id]["doctor_login_id"] == "AB1234"

        # 6. Regular doctor AB1234 cannot access hospital-admin doctor management endpoints (403)
        assert client.get("/auth/admin/doctors", headers=ab_headers).status_code == 403
        assert client.get("/auth/admin/doctors", headers=sv_headers).status_code == 200

        # 7. Cross-hospital doctor (BMH) MUST receive 404 for patient 123456 and ALL related records/artifacts
        assert (
            client.get(
                "/patients/lookup", params={"hospital_patient_id": "123456"}, headers=bmh_headers
            ).status_code
            == 404
        )
        assert (
            client.get("/patients", params={"exact_mrn": "123456"}, headers=bmh_headers).json()
            == []
        )
        assert client.get(f"/patients/{patient_uuid}", headers=bmh_headers).status_code == 404
        assert (
            client.get(f"/patients/{patient_uuid}/screenings", headers=bmh_headers).status_code
            == 404
        )
        assert (
            client.get(
                "/screenings", params={"patient_id": patient_uuid}, headers=bmh_headers
            ).status_code
            == 404
        )
        assert client.get(f"/screenings/{sc_sv_id}", headers=bmh_headers).status_code == 404
        assert client.get(f"/screenings/{sc_ab_id}", headers=bmh_headers).status_code == 404
        for kind in ("original", "gradcam", "report"):
            assert (
                client.get(
                    f"/screenings/{sc_sv_id}/artifacts/{kind}", headers=bmh_headers
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/screenings/{sc_sv_id}/artifacts/{kind}/content", headers=bmh_headers
                ).status_code
                == 404
            )
        assert (
            client.post(
                "/predict",
                params={"patient_id": patient_uuid},
                headers=bmh_headers,
                files={"file": ("forged.png", png_a, "image/png")},
            ).status_code
            == 404
        )

        # 8. Forged hospital_id / doctor_id in request bodies rejected with 422
        assert (
            client.post(
                "/patients",
                headers=ab_headers,
                json={
                    "hospital_patient_id": "999999",
                    "full_name": "Forged Patient",
                    "hospital_id": hosp_a_id,
                },
            ).status_code
            == 422
        )
        assert (
            client.patch(
                f"/screenings/{sc_sv_id}",
                headers=ab_headers,
                json={"doctor_id": ab_id},
            ).status_code
            == 422
        )

        # 9. Historical/NULL doctor_id record is preserved as NULL without arbitrary reassignment
        engine = create_db_engine(db_url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE screening_records SET doctor_id = NULL WHERE id = :sid"
                ),
                {"sid": sc_sv_id},
            )
        engine.dispose()
        after_null = client.get(f"/screenings/{sc_sv_id}", headers=ab_headers)
        assert after_null.status_code == 200
        assert after_null.json()["doctor_id"] is None
        assert after_null.json()["doctor_name"] is None
        assert after_null.json()["doctor_login_id"] is None

        # 10. Disabled doctor is immediately blocked (403)
        assert (
            client.post(f"/auth/admin/doctors/{ab_id}/disable", headers=sv_headers).status_code
            == 200
        )
        assert (
            client.get(
                "/patients/lookup", params={"hospital_patient_id": "123456"}, headers=ab_headers
            ).status_code
            == 403
        )
        assert (
            client.get(f"/patients/{patient_uuid}/screenings", headers=ab_headers).status_code
            == 403
        )


def test_account_switching_via_cookie_session_clears_previous_doctor_context(
    tmp_path: Path,
) -> None:
    """Verify cookie logout + re-login as another hospital's doctor cannot access previous session's patient."""
    app, db_url = _create_app(tmp_path)

    with TestClient(app) as browser_client:
        bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="SV1234",
            full_name="Dr. Sourav Venu",
            password="SvAdminPassword#2026!",
            database_url=db_url,
        )
        bootstrap_first_hospital_admin(
            hospital_code="BMH",
            hospital_name="Baby Memorial Hospital",
            login_id="BMH-DOC",
            full_name="Dr. BMH Doctor",
            password="BmhDoctorPassword#2026!",
            database_url=db_url,
        )

        csrf = {CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED}

        # SV1234 logs in via HttpOnly cookie and creates patient 123456
        assert (
            browser_client.post(
                "/auth/login",
                json={"doctor_id": "SV1234", "password": "SvAdminPassword#2026!"},
            ).status_code
            == 200
        )
        created = browser_client.post(
            "/patients",
            headers=csrf,
            json={"hospital_patient_id": "123456", "full_name": "Aster Patient"},
        )
        assert created.status_code == 201
        pat_id = created.json()["id"]

        # SV1234 logs out -> cookie cleared and JWT revoked
        assert browser_client.post("/auth/logout", headers=csrf).status_code == 200
        assert (
            browser_client.get(
                "/patients/lookup", params={"hospital_patient_id": "123456"}
            ).status_code
            == 401
        )

        # BMH-DOC logs in on the SAME browser client -> cannot see Aster's patient 123456
        assert (
            browser_client.post(
                "/auth/login",
                json={"doctor_id": "BMH-DOC", "password": "BmhDoctorPassword#2026!"},
            ).status_code
            == 200
        )
        me = browser_client.get("/auth/me")
        assert me.status_code == 200
        assert me.json()["hospital_login_id"] == "BMH-DOC"
        assert (
            browser_client.get(
                "/patients/lookup", params={"hospital_patient_id": "123456"}
            ).status_code
            == 404
        )
        assert browser_client.get(f"/patients/{pat_id}/screenings").status_code == 404


def test_doctor_own_screenings_mine_endpoint_isolation_and_persistence_across_relogin(
    tmp_path: Path,
) -> None:
    """Verify GET /screenings/mine returns only the authenticated doctor's own screenings across re-logins."""
    app, db_url = _create_app(tmp_path)
    png_bytes = _make_synthetic_png()

    with TestClient(app) as client:
        _, sp_id = bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="SP1234",
            full_name="Sourav Venu",
            password="SpAdminPassword#2026!",
            database_url=db_url,
        )
        sp_token = _login_bearer(client, doctor_id="SP1234", password="SpAdminPassword#2026!")
        sp_headers = {"Authorization": f"Bearer {sp_token}"}

        reg_ab = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Ananya Bhat",
                "doctor_id": "AB1234",
                "hospital_code": "ASTER",
                "password": "AbDoctorPassword#2026",
            },
        )
        assert reg_ab.status_code == 201
        ab_id = reg_ab.json()["doctor"]["id"]
        assert client.post(f"/auth/admin/doctors/{ab_id}/approve", headers=sp_headers).status_code == 200
        ab_token = _login_bearer(client, doctor_id="AB1234", password="AbDoctorPassword#2026")
        ab_headers = {"Authorization": f"Bearer {ab_token}"}

        # Unauthenticated /screenings/mine is rejected (401)
        with TestClient(app) as unauth:
            assert unauth.get("/screenings/mine").status_code == 401

        # SP1234 creates patient P1 and performs screening S1
        p1 = client.post(
            "/patients",
            headers=sp_headers,
            json={"hospital_patient_id": "123456", "full_name": "Patient One"},
        ).json()["id"]
        s1 = client.post(
            "/predict",
            params={"patient_id": p1},
            headers=sp_headers,
            files={"file": ("s1.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]

        # AB1234 (same hospital) performs screening S2 on the same patient P1
        s2 = client.post(
            "/predict",
            params={"patient_id": p1},
            headers=ab_headers,
            files={"file": ("s2.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]

        # SP1234's /screenings/mine returns ONLY S1 (never AB1234's S2)
        sp_mine = client.get("/screenings/mine", headers=sp_headers)
        assert sp_mine.status_code == 200
        assert [r["id"] for r in sp_mine.json()] == [s1]
        assert sp_mine.json()[0]["doctor_id"] == sp_id
        assert sp_mine.json()[0]["doctor_name"] == "Sourav Venu"
        assert sp_mine.json()[0]["doctor_login_id"] == "SP1234"

        # AB1234's /screenings/mine returns ONLY S2 (never SP1234's S1)
        ab_mine = client.get("/screenings/mine", headers=ab_headers)
        assert ab_mine.status_code == 200
        assert [r["id"] for r in ab_mine.json()] == [s2]
        assert ab_mine.json()[0]["doctor_id"] == ab_id
        assert ab_mine.json()[0]["doctor_login_id"] == "AB1234"

        # Logout and re-login as SP1234 -> S1 still appears, S2 still hidden from /screenings/mine
        csrf = {CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED}
        with TestClient(app) as browser:
            assert browser.post(
                "/auth/login", json={"doctor_id": "SP1234", "password": "SpAdminPassword#2026!"}
            ).status_code == 200
            assert [r["id"] for r in browser.get("/screenings/mine").json()] == [s1]
            assert browser.post("/auth/logout", headers=csrf).status_code == 200
            assert browser.get("/screenings/mine").status_code == 401
            assert browser.post(
                "/auth/login", json={"doctor_id": "SP1234", "password": "SpAdminPassword#2026!"}
            ).status_code == 200
            assert [r["id"] for r in browser.get("/screenings/mine").json()] == [s1]

        # Explicit Patient Hospital ID lookup still returns BOTH S1 and S2 within the same hospital
        both = client.get(f"/patients/{p1}/screenings", headers=ab_headers).json()
        assert {r["id"] for r in both} == {s1, s2}


def test_page_refresh_and_frontend_context_never_auto_fetch_patient_history() -> None:
    """Static regression guard: login/refresh loads only /screenings/mine, never unscoped hospital lists, and PDF uses dynamic reviewer."""
    repo_root = Path(__file__).resolve().parents[1]
    ctx_src = (
        repo_root / "frontend" / "src" / "context" / "RetinaGuardContext.tsx"
    ).read_text(encoding="utf-8")
    pdf_src = (
        repo_root / "frontend" / "src" / "services" / "pdfReport.ts"
    ).read_text(encoding="utf-8")
    report_src = (
        repo_root / "frontend" / "src" / "components" / "ReportView.tsx"
    ).read_text(encoding="utf-8")

    # No browser persistence of selected patient or screenings across refreshes
    assert "localStorage" not in ctx_src
    assert "sessionStorage" not in ctx_src
    # No unscoped listPatients() / listScreenings() auto-hydration on mount or login
    assert "listPatients(" not in ctx_src
    assert "listScreenings(" not in ctx_src
    # Doctor-scoped /screenings/mine hydration + session sequence guard
    assert "listMyScreenings()" in ctx_src
    assert "authSessionSeqRef" in ctx_src
    assert "clearClinicalSessionState()" in ctx_src
    # Dynamic reviewer label in PDF report and preview (uses persisted reviewedByDoctorName only)
    assert "Status: Reviewed by Clinician" not in pdf_src
    assert "reviewedByDoctorName" in pdf_src
    assert "formatReviewerLabel(" in pdf_src
    assert "formatReviewerLabel(" in report_src


def test_alembic_0006_reviewed_by_doctor_id_chain_upgrade_downgrade_and_postgres_ddl(
    tmp_path: Path,
) -> None:
    """Verify full migration chain 0001->0006 upgrade, 0006->0005 downgrade, and PostgreSQL DDL."""
    import os
    import subprocess
    import sys
    from sqlalchemy import inspect

    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_0006.db"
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
    cols = {c["name"] for c in inspect(engine).get_columns("screening_records")}
    assert "reviewed_by_doctor_id" in cols
    engine.dispose()

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0005_unique_doctor_id"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade 0005 failed: {down.stderr}\n{down.stdout}"

    engine_after = create_db_engine(sqlite_url)
    cols_after = {c["name"] for c in inspect(engine_after).get_columns("screening_records")}
    assert "reviewed_by_doctor_id" not in cols_after
    engine_after.dispose()

    # Offline PostgreSQL DDL check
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
    assert "reviewed_by_doctor_id" in pg_sql.stdout
    assert "ix_screening_records_reviewed_by_doctor_id" in pg_sql.stdout


def test_persistent_reviewer_identity_separate_from_performing_doctor(
    tmp_path: Path,
) -> None:
    """Verify reviewer identity is stored separately from performing doctor and persists across sessions."""
    app, db_url = _create_app(tmp_path)
    png_bytes = _make_synthetic_png()

    with TestClient(app) as client:
        _, sp_id = bootstrap_first_hospital_admin(
            hospital_code="ASTER",
            hospital_name="Aster Hospital",
            login_id="SP1234",
            full_name="Sourav Venu",
            password="SpAdminPassword#2026!",
            database_url=db_url,
        )
        sp_token = _login_bearer(client, doctor_id="SP1234", password="SpAdminPassword#2026!")
        sp_headers = {"Authorization": f"Bearer {sp_token}"}

        reg_ab = client.post(
            "/auth/register",
            json={
                "full_name": "Dr. Ananya Bhat",
                "doctor_id": "AB1234",
                "hospital_code": "ASTER",
                "password": "AbDoctorPassword#2026",
            },
        )
        ab_id = reg_ab.json()["doctor"]["id"]
        assert client.post(f"/auth/admin/doctors/{ab_id}/approve", headers=sp_headers).status_code == 200
        ab_token = _login_bearer(client, doctor_id="AB1234", password="AbDoctorPassword#2026")
        ab_headers = {"Authorization": f"Bearer {ab_token}"}

        pat_id = client.post(
            "/patients",
            headers=sp_headers,
            json={"hospital_patient_id": "123456", "full_name": "Patient One"},
        ).json()["id"]

        # 1. Same doctor (SP1234) performs and reviews screening S1
        s1 = client.post(
            "/predict",
            params={"patient_id": pat_id},
            headers=sp_headers,
            files={"file": ("s1.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]
        rev1 = client.patch(
            f"/screenings/{s1}", headers=sp_headers, json={"clinician_reviewed": True}
        )
        assert rev1.status_code == 200
        assert rev1.json()["doctor_id"] == sp_id
        assert rev1.json()["reviewed_by_doctor_id"] == sp_id
        assert rev1.json()["reviewed_by_doctor_name"] == "Sourav Venu"
        assert rev1.json()["reviewed_by_doctor_login_id"] == "SP1234"

        # 2. Different doctor (AB1234) reviews SP1234's screening S2 -> performing doctor stays SP1234, reviewer is AB1234
        s2 = client.post(
            "/predict",
            params={"patient_id": pat_id},
            headers=sp_headers,
            files={"file": ("s2.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]
        rev2 = client.patch(
            f"/screenings/{s2}", headers=ab_headers, json={"clinician_reviewed": True}
        )
        assert rev2.status_code == 200
        assert rev2.json()["doctor_id"] == sp_id
        assert rev2.json()["doctor_name"] == "Sourav Venu"
        assert rev2.json()["reviewed_by_doctor_id"] == ab_id
        assert rev2.json()["reviewed_by_doctor_name"] == "Dr. Ananya Bhat"
        assert rev2.json()["reviewed_by_doctor_login_id"] == "AB1234"

        # 3. Persists across fresh retrieval by SP1234 (both /screenings/{id} and /screenings/mine)
        sp_refetch = client.get(f"/screenings/{s2}", headers=sp_headers).json()
        assert sp_refetch["doctor_id"] == sp_id
        assert sp_refetch["reviewed_by_doctor_id"] == ab_id
        assert sp_refetch["reviewed_by_doctor_name"] == "Dr. Ananya Bhat"

        sp_mine = {r["id"]: r for r in client.get("/screenings/mine", headers=sp_headers).json()}
        assert sp_mine[s2]["reviewed_by_doctor_name"] == "Dr. Ananya Bhat"

        # 4. Historical reviewed record with NULL reviewed_by_doctor_id remains NULL (never inferred)
        engine = create_db_engine(db_url)
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE screening_records SET reviewed_by_doctor_id = NULL WHERE id = :sid"),
                {"sid": s1},
            )
        engine.dispose()
        legacy = client.get(f"/screenings/{s1}", headers=ab_headers).json()
        assert legacy["clinician_reviewed"] is True
        assert legacy["reviewed_by_doctor_id"] is None
        assert legacy["reviewed_by_doctor_name"] is None



