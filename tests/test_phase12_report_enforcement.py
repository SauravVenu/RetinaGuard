"""Phase 12 regression tests: mandatory 3-step report generation enforcement & ResultsView UI."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.auth import hash_password
from backend.db import Base, create_db_engine, create_session_factory
from backend.main import create_app
from backend.models import Doctor, Hospital, Patient, ScreeningRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_strict_app(tmp_path: Path):
    db_path = tmp_path / "phase12_report.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)
    Base.metadata.create_all(bind=engine)

    with session_factory() as db:
        hosp_a = Hospital(name="Hospital Alpha", code="HOSP-A")
        hosp_b = Hospital(name="Hospital Beta", code="HOSP-B")
        db.add_all([hosp_a, hosp_b])
        db.flush()

        doc_a = Doctor(
            hospital_id=hosp_a.id,
            full_name="Dr. Alpha",
            hospital_login_id="DOCA100",
            password_hash=hash_password("AlphaPass#2026!"),
            role="doctor",
            status="active",
        )
        doc_b = Doctor(
            hospital_id=hosp_b.id,
            full_name="Dr. Beta",
            hospital_login_id="DOCB200",
            password_hash=hash_password("BetaPass#2026!"),
            role="doctor",
            status="active",
        )
        db.add_all([doc_a, doc_b])
        db.commit()
        ids = {"hosp_a": hosp_a.id, "hosp_b": hosp_b.id, "doc_a": doc_a.id, "doc_b": doc_b.id}

    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        require_auth=True,
        require_patient_for_predict=True,
        jwt_secret="phase12-report-enforcement-secret-key-32bytes!",
        env="test",
        storage_dir=str(tmp_path / "private_storage"),
    )
    return app, session_factory, ids


def test_backend_report_pdf_enforcement_all_conditions(tmp_path: Path) -> None:
    app, session_factory, ids = _build_strict_app(tmp_path)
    pdf_bytes = b"%PDF-1.4\n%valid-test-report\n%%EOF\n"
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(130, 75, 55)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with session_factory() as db:
        p_valid = Patient(
            hospital_id=ids["hosp_a"],
            hospital_patient_id="MRN-VALID-1",
            full_name="Valid Patient",
            age=48,
            sex="Female",
        )
        p_incomplete = Patient(
            hospital_id=ids["hosp_a"],
            hospital_patient_id="MRN-INC-1",
            full_name="Incomplete Patient",
            age=None,
            sex=None,
        )
        p_other = Patient(
            hospital_id=ids["hosp_b"],
            hospital_patient_id="MRN-OTHER-1",
            full_name="Other Hospital Patient",
            age=55,
            sex="Male",
        )
        db.add_all([p_valid, p_incomplete, p_other])
        db.flush()

        sc_incomplete_patient = ScreeningRecord(
            hospital_id=ids["hosp_a"],
            patient_id=p_incomplete.id,
            doctor_id=ids["doc_a"],
            reference_id="RG-INC-001",
            eye="Right Eye (OD)",
            predicted_grade=2,
            predicted_label="Moderate",
            confidence=0.82,
            is_uncertain=False,
            probabilities_json='{"0":0.05,"1":0.08,"2":0.82,"3":0.03,"4":0.02}',
            model_architecture="efficientnet_b0",
            model_version="v1",
            original_filename="eye.png",
        )
        sc_no_image = ScreeningRecord(
            hospital_id=ids["hosp_a"],
            patient_id=p_valid.id,
            doctor_id=ids["doc_a"],
            reference_id="RG-NOIMG-001",
            eye="Left Eye (OS)",
            predicted_grade=1,
            predicted_label="Mild",
            confidence=0.77,
            is_uncertain=False,
            probabilities_json='{"0":0.10,"1":0.77,"2":0.10,"3":0.02,"4":0.01}',
            model_architecture="efficientnet_b0",
            model_version="v1",
            original_filename=None,
            original_image_storage_ref=None,
        )
        sc_other_hosp = ScreeningRecord(
            hospital_id=ids["hosp_b"],
            patient_id=p_other.id,
            doctor_id=ids["doc_b"],
            reference_id="RG-OTHER-001",
            eye="Right Eye (OD)",
            predicted_grade=0,
            predicted_label="No DR",
            confidence=0.95,
            is_uncertain=False,
            probabilities_json='{"0":0.95,"1":0.03,"2":0.01,"3":0.01,"4":0.0}',
            model_architecture="efficientnet_b0",
            model_version="v1",
            original_filename="other.png",
        )
        sc_filename_only = ScreeningRecord(
            hospital_id=ids["hosp_a"],
            patient_id=p_valid.id,
            doctor_id=ids["doc_a"],
            reference_id="RG-FNAME-ONLY-001",
            eye="Right Eye (OD)",
            predicted_grade=2,
            predicted_label="Moderate",
            confidence=0.84,
            is_uncertain=False,
            probabilities_json='{"0":0.04,"1":0.08,"2":0.84,"3":0.02,"4":0.02}',
            model_architecture="efficientnet_b0",
            model_version="v1",
            original_filename="spoofed_filename.png",
            original_image_storage_ref=None,
        )
        db.add_all([sc_incomplete_patient, sc_no_image, sc_other_hosp, sc_filename_only])
        db.commit()
        valid_patient_id = p_valid.id
        inc_sc_id = sc_incomplete_patient.id
        no_img_sc_id = sc_no_image.id
        other_sc_id = sc_other_hosp.id
        fname_only_sc_id = sc_filename_only.id

    with TestClient(app) as client:
        # 1. Direct unauthenticated call -> 401
        r_unauth = client.post(
            f"/screenings/{inc_sc_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_unauth.status_code == 401

        login = client.post(
            "/auth/login",
            json={"doctor_id": "DOCA100", "password": "AlphaPass#2026!"},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 2. Invalid / non-existent screeningRecordId -> 404
        r_unknown = client.post(
            "/screenings/non-existent-screening-id/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_unknown.status_code == 404

        # 3. Cross-hospital screening -> 404
        r_cross = client.post(
            f"/screenings/{other_sc_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_cross.status_code == 404

        # 4. Incomplete patient details -> 422
        r_inc = client.post(
            f"/screenings/{inc_sc_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_inc.status_code == 422

        # 5. Missing uploaded image -> 422
        r_no_img = client.post(
            f"/screenings/{no_img_sc_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_no_img.status_code == 422

        # 5b. Filename populated but original_image_storage_ref is NULL -> 422
        r_fname_only = client.post(
            f"/screenings/{fname_only_sc_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_fname_only.status_code == 422

        # 6. Complete valid workflow (saved patient + uploaded image + completed prediction) -> 200
        pred = client.post(
            "/predict",
            params={"patient_id": valid_patient_id, "eye": "Left Eye (OS)", "include_gradcam": "false"},
            files={"file": ("fundus.png", png_bytes, "image/png")},
            headers=headers,
        )
        assert pred.status_code == 200
        real_screening_id = pred.json()["screening_record_id"]
        assert real_screening_id

        r_ok = client.post(
            f"/screenings/{real_screening_id}/report",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["report_storage_ref"] is not None


def test_results_view_removes_new_screening_and_enforces_report_guard() -> None:
    results_src = (REPO_ROOT / "frontend" / "src" / "components" / "ResultsView.tsx").read_text(
        encoding="utf-8"
    )
    report_src = (REPO_ROOT / "frontend" / "src" / "components" / "ReportView.tsx").read_text(
        encoding="utf-8"
    )
    assert "New Screening" not in results_src
    assert "Generate Report" in results_src
    assert "disabled={!canGenerateReport}" in results_src
    assert "hasValidPersistedPatient" in results_src
    assert "hasPersistedScreening" in results_src
    assert "hasValidPersistedPatient" in report_src
    # Frontend must NOT accept fileName alone as proof of an uploaded image.
    assert "currentScreening.fileName" not in results_src
    assert "currentScreening.fileName" not in report_src
    assert "originalImageDataUrl && originalImageDataUrl.trim()" in results_src
    assert "currentScreening.originalImageDataUrl && currentScreening.originalImageDataUrl.trim()" in report_src
    # ReportView must build PDF -> upload/validate on backend -> download ONLY after backend succeeds.
    assert "generateAndDownloadClinicalPdf" not in report_src
    build_pos = report_src.index("await buildClinicalPdfReport(")
    upload_pos = report_src.index("await uploadScreeningReportPdf(")
    download_pos = report_src.index("triggerClinicalPdfDownload(pdfResult)")
    assert build_pos < upload_pos < download_pos

    # Reviewer identity: actual reviewing doctor name + Doctor ID (never generic "Reviewed by Clinician").
    pdf_src = (REPO_ROOT / "frontend" / "src" / "services" / "pdfReport.ts").read_text(
        encoding="utf-8"
    )
    assert "Reviewed by Clinician" not in pdf_src
    assert "Reviewed by Clinician" not in report_src
    assert "formatReviewerDoctorId" in pdf_src
    assert "formatReviewerDoctorId" in report_src
    assert "Doctor ID: ${rawId}" in pdf_src
    assert "Draft — Not Reviewed" in pdf_src
    assert "Draft — Not Reviewed" in report_src
    assert "clinicianReviewed && !hasPersistedReviewer" in report_src


def test_report_view_blocks_reviewed_pdf_while_reviewer_save_in_progress() -> None:
    """Optimistic reviewer name/ID must NOT enable PDF generation while PATCH is in flight."""
    report_src = (REPO_ROOT / "frontend" / "src" / "components" / "ReportView.tsx").read_text(
        encoding="utf-8"
    )
    assert "isSavingScreeningUpdate" in report_src
    assert "const isSavingReviewerDetails = Boolean(clinicianReviewed && isSavingScreeningUpdate);" in report_src
    assert "!isSavingScreeningUpdate && reviewerLabel && reviewerIdLabel" in report_src
    assert "disabled={isGenerating || isSavingReviewerDetails}" in report_src
    assert "Saving reviewer details. Please wait before generating the PDF." in report_src
    # Guard must run before buildClinicalPdfReport.
    guard_pos = report_src.index("if (isSavingReviewerDetails)")
    build_pos = report_src.index("await buildClinicalPdfReport(")
    assert guard_pos < build_pos
