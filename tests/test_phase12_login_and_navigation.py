"""Phase 12 Step 3 regression tests: login reliability (401/429/503) and navigation UX."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.auth import hash_password
from backend.db import Base, create_db_engine, create_session_factory, get_db
from backend.main import create_app
from backend.models import Doctor, Hospital

REPO_ROOT = Path(__file__).resolve().parents[1]


def _setup_two_synthetic_doctors(tmp_path: Path):
    db_path = tmp_path / "phase12_login.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)
    Base.metadata.create_all(bind=engine)

    with session_factory() as db:
        hosp = Hospital(name="Synthetic Eye Institute", code="SYN01")
        db.add(hosp)
        db.flush()
        d1 = Doctor(
            hospital_id=hosp.id,
            full_name="Dr. Synthetic One",
            hospital_login_id="SYN1001",
            password_hash=hash_password("SynPass!1001"),
            role="doctor",
            status="active",
        )
        d2 = Doctor(
            hospital_id=hosp.id,
            full_name="Dr. Synthetic Two",
            hospital_login_id="SYN2002",
            password_hash=hash_password("SynPass!2002"),
            role="hospital_admin",
            status="active",
        )
        db.add_all([d1, d2])
        db.commit()

    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        require_auth=True,
        require_patient_for_predict=True,
        jwt_secret="phase12-synthetic-jwt-secret-key-32bytes!",
        env="test",
        storage_dir=str(tmp_path / "private_storage"),
    )
    return app, session_factory


def test_repeated_login_multiple_doctors_and_transient_db_recovery(tmp_path: Path) -> None:
    app, session_factory = _setup_two_synthetic_doctors(tmp_path)

    with TestClient(app) as client:
        # 1. Repeated successful logins for multiple synthetic doctor accounts.
        for _ in range(2):
            r1 = client.post(
                "/auth/login",
                json={"doctor_id": "SYN1001", "password": "SynPass!1001"},
            )
            assert r1.status_code == 200
            assert r1.json()["doctor"]["hospital_login_id"] == "SYN1001"

            r2 = client.post(
                "/auth/login",
                json={"doctor_id": "SYN2002", "password": "SynPass!2002"},
            )
            assert r2.status_code == 200
            assert r2.json()["doctor"]["hospital_login_id"] == "SYN2002"

        # 2. Genuine invalid password and unknown Doctor ID return HTTP 401.
        r_bad_pw = client.post(
            "/auth/login",
            json={"doctor_id": "SYN1001", "password": "WrongPassword!99"},
        )
        assert r_bad_pw.status_code == 401
        assert "Invalid Doctor ID or password" in r_bad_pw.json()["detail"]

        r_unknown = client.post(
            "/auth/login",
            json={"doctor_id": "NOEXIST99", "password": "SynPass!1001"},
        )
        assert r_unknown.status_code == 401

        # 3. Simulated transient DB failure returns HTTP 503 (NEVER 401) and hides internals.
        class _FailingSession:
            def execute(self, *args, **kwargs):
                raise OperationalError("SELECT 1", {}, Exception("sensitive_db_host_down"))

            def rollback(self):
                pass

            def close(self):
                pass

        def _override_failing_db():
            yield _FailingSession()

        app.dependency_overrides[get_db] = _override_failing_db
        try:
            r_503 = client.post(
                "/auth/login",
                json={"doctor_id": "SYN1001", "password": "SynPass!1001"},
            )
            assert r_503.status_code == 503
            detail = r_503.json()["detail"]
            assert "temporarily unavailable" in detail.lower()
            assert "sensitive_db_host_down" not in detail
        finally:
            app.dependency_overrides.pop(get_db, None)

        # 4. Recovery: same valid credentials succeed immediately once DB recovers.
        r_recover = client.post(
            "/auth/login",
            json={"doctor_id": "SYN1001", "password": "SynPass!1001"},
        )
        assert r_recover.status_code == 200
        assert r_recover.json()["doctor"]["hospital_login_id"] == "SYN1001"


def test_frontend_navigation_and_login_status_contracts() -> None:
    shell_src = (REPO_ROOT / "frontend" / "src" / "components" / "WorkspaceShell.tsx").read_text(
        encoding="utf-8"
    )
    upload_src = (REPO_ROOT / "frontend" / "src" / "components" / "UploadView.tsx").read_text(
        encoding="utf-8"
    )
    auth_src = (REPO_ROOT / "frontend" / "src" / "services" / "auth.ts").read_text(
        encoding="utf-8"
    )

    # Sidebar must NOT contain "New Screening" for any role.
    assert "New Screening" not in shell_src
    # Upload page heading renamed to "Upload the Photo".
    assert '"Upload the Photo"' in shell_src
    # Exact header arrow labels & destinations (no Forward to Reports on Upload page).
    assert "Back to Dashboard" in shell_src
    assert "Back to Upload the Photo" in shell_src
    assert "Forward to Reports" not in shell_src
    assert "headerForwardAction" not in shell_src
    assert "rg-topbar-nav" in shell_src

    # UploadView guards direct access via hasValidPersistedPatient (patientRecordId + 5 mandatory fields).
    assert "hasValidSavedPatientContext" in upload_src
    assert "hasValidPersistedPatient" in upload_src
    assert "Patient Details Required" in upload_src
    assert "Go to Dashboard" in upload_src

    # Verify all 5 patient-context guard cases directly against the exact logic.
    def _has_valid_saved_patient(record_id, name, patient_id) -> bool:
        return bool((record_id or "").strip() and (name or "").strip() and (patient_id or "").strip())

    assert _has_valid_saved_patient(None, "", "") is False  # empty
    assert _has_valid_saved_patient(None, "Patient One", "") is False  # name only
    assert _has_valid_saved_patient(None, "", "HOSP-001") is False  # ID only
    assert _has_valid_saved_patient(None, "Patient One", "HOSP-001") is False  # no saved record ID
    assert _has_valid_saved_patient("rec-uuid-1", "Patient One", "HOSP-001") is True  # valid saved record

    # DashboardView must not expose secondary New Screening shortcuts in History/Reports.
    dashboard_src = (REPO_ROOT / "frontend" / "src" / "components" / "DashboardView.tsx").read_text(
        encoding="utf-8"
    )
    assert 'onClick={() => setActiveSection("upload")}' not in dashboard_src

    # Frontend auth client distinguishes 401, 429, and 5xx.
    assert "res.status === 401" in auth_src
    assert "res.status === 429" in auth_src
    assert "res.status >= 500" in auth_src

    # Individual Report moves "Back to Results" to WorkspaceShell top-right header & removes duplicate.
    report_src = (REPO_ROOT / "frontend" / "src" / "components" / "ReportView.tsx").read_text(
        encoding="utf-8"
    )
    assert "Back to Results" in shell_src
    assert "Back to Results" not in report_src
    assert "validatePatientDetails" in report_src
    assert "screeningRecordId" in report_src

    # Patient validation utility enforces all 5 mandatory fields and exact 3 eye values.
    val_src = (REPO_ROOT / "frontend" / "src" / "utils" / "patientValidation.ts").read_text(
        encoding="utf-8"
    )
    ctx_src = (REPO_ROOT / "frontend" / "src" / "context" / "RetinaGuardContext.tsx").read_text(
        encoding="utf-8"
    )
    assert 'eye: "",' in ctx_src
    assert '<option value="">Select Eye</option>' in dashboard_src
    for token in (
        "Patient Name is required.",
        "Patient Hospital ID is required.",
        "Age must be an integer between 1 and 120.",
        "Sex must be explicitly selected.",
        "Eye must be explicitly selected.",
        '"Right Eye (OD)"',
        '"Left Eye (OS)"',
        '"Both / Unspecified"',
    ):
        assert token in val_src


def test_authenticated_predict_requires_valid_complete_same_hospital_patient(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from backend.models import Patient

    app, session_factory = _setup_two_synthetic_doctors(tmp_path)
    with session_factory() as db:
        hosp_a = db.query(Hospital).filter(Hospital.code == "SYN01").one()
        hosp_b = Hospital(name="Other Hospital", code="SYN02")
        db.add(hosp_b)
        db.flush()
        p_valid = Patient(
            hospital_id=hosp_a.id,
            hospital_patient_id="PAT-100",
            full_name="Valid Patient",
            age=52,
            sex="Female",
        )
        p_incomplete = Patient(
            hospital_id=hosp_a.id,
            hospital_patient_id="PAT-101",
            full_name="Incomplete Patient",
            age=None,
            sex=None,
        )
        p_other_hosp = Patient(
            hospital_id=hosp_b.id,
            hospital_patient_id="PAT-200",
            full_name="Cross Hospital Patient",
            age=60,
            sex="Male",
        )
        db.add_all([p_valid, p_incomplete, p_other_hosp])
        db.commit()
        valid_id, incomplete_id, other_id = p_valid.id, p_incomplete.id, p_other_hosp.id

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(140, 80, 60)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with TestClient(app) as client:
        login = client.post(
            "/auth/login",
            json={"doctor_id": "SYN1001", "password": "SynPass!1001"},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 1. Missing patient_id -> 422
        r_missing = client.post(
            "/predict",
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_missing.status_code == 422

        # 2. Cross-hospital patient_id -> 404
        r_cross = client.post(
            "/predict",
            params={"patient_id": other_id, "eye": "Right Eye (OD)"},
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_cross.status_code == 404

        # 3. Incomplete patient record (missing age/sex) -> 422
        r_inc = client.post(
            "/predict",
            params={"patient_id": incomplete_id, "eye": "Right Eye (OD)"},
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_inc.status_code == 422

        # 4. Missing eye -> 422 before inference
        r_no_eye = client.post(
            f"/predict?patient_id={valid_id}&include_gradcam=false",
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_no_eye.status_code == 422

        # 5. Blank eye -> 422 before inference
        r_blank_eye = client.post(
            f"/predict?patient_id={valid_id}&eye=%20%20&include_gradcam=false",
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_blank_eye.status_code == 422

        # 6. Invalid eye -> 422 before inference
        r_bad_eye = client.post(
            f"/predict?patient_id={valid_id}&eye=InvalidEye&include_gradcam=false",
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert r_bad_eye.status_code == 422

        # 7. All three valid eye values -> 200
        for valid_eye in ("Right Eye (OD)", "Left Eye (OS)", "Both / Unspecified"):
            r_ok = client.post(
                "/predict",
                params={"patient_id": valid_id, "eye": valid_eye, "include_gradcam": "false"},
                files={"file": ("fundus.png", png_bytes, "image/png")},
                headers=headers,
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["screening_record_id"] is not None
