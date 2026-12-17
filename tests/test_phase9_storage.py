"""Phase 9 Step C: Private Supabase/local storage, signed URLs, PDF archiving, and isolation tests."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import httpx
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import func, inspect, select

from backend.auth import CSRF_HEADER_EXPECTED, CSRF_HEADER_NAME
from backend.bootstrap_admin import bootstrap_first_hospital_admin
from backend.db import create_db_engine, create_session_factory
from backend.main import create_app
from backend.models import ScreeningRecord
from backend.storage import (
    LocalPrivateStorageBackend,
    StorageError,
    StorageObjectNotFoundError,
    StoragePathError,
    SupabaseStorageBackend,
    build_screening_object_path,
    validate_hospital_object_path,
)

TEST_JWT_SECRET = "test-only-retinaguard-phase9-stepc-secret-0123456789"


def _make_synthetic_png() -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[12:52, 12:52] = [175, 110, 70]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_pdf() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _create_stepc_app(tmp_path: Path, *, storage_backend=None):
    db_file = tmp_path / "phase9_stepc.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    storage_dir = tmp_path / "private_storage"
    app = create_app(
        checkpoint_path=str(tmp_path / "nonexistent_checkpoint.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=TEST_JWT_SECRET,
        env="test",
        require_auth=True,
        storage_backend=storage_backend,
        storage_dir=str(storage_dir),
    )
    return app, db_url, storage_dir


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


def test_alembic_0003_original_image_ref_migration_sqlite_and_postgres_ddl(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sqlite_path = tmp_path / "alembic_stepc.db"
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
    assert "original_image_storage_ref" in cols
    assert "gradcam_storage_ref" in cols
    assert "report_storage_ref" in cols
    engine.dispose()

    down = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0002_patients_and_screenings"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down.returncode == 0, f"alembic downgrade 0002 failed: {down.stderr}"

    engine_after = create_db_engine(sqlite_url)
    cols_after = {c["name"] for c in inspect(engine_after).get_columns("screening_records")}
    assert "original_image_storage_ref" not in cols_after
    engine_after.dispose()

    # Offline PostgreSQL DDL check (does NOT claim live Supabase/RLS verification)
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
    assert "original_image_storage_ref" in pg_sql.stdout


def test_storage_path_layout_and_traversal_rejection() -> None:
    valid = build_screening_object_path(
        hospital_id="hosp-123",
        patient_id="pat-456",
        screening_id="scr-789",
        artifact_kind="original",
        extension="png",
    )
    assert valid == "hospitals/hosp-123/patients/pat-456/screenings/scr-789/original.png"

    invalid_paths = [
        "hospitals/hosp-123/../other/file.png",
        "hospitals/hosp-123/%2e%2e/other/file.png",
        "hospitals/hosp-123/%252e%252e/other/file.png",
        "/hospitals/hosp-123/patients/p/screenings/s/original.png",
        "hospitals\\hosp-123\\patients\\p\\original.png",
        "hospitals/other-hospital/patients/p/screenings/s/original.png",
        "https://public.example/file.png",
        "data:image/png;base64,AAAA",
    ]
    for bad in invalid_paths:
        with pytest.raises(StoragePathError):
            validate_hospital_object_path(bad, expected_hospital_id="hosp-123")


def test_private_storage_upload_signed_url_pdf_archiving_and_cross_hospital_isolation(
    tmp_path: Path,
) -> None:
    app, db_url, storage_dir = _create_stepc_app(tmp_path)
    png_bytes = _make_synthetic_png()
    pdf_bytes = _make_synthetic_pdf()

    with TestClient(app) as client:
        hosp_a_id, _ = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-ST-A",
            full_name="Admin Storage A",
            password="AdminStorageA#2026!",
            database_url=db_url,
        )
        bootstrap_first_hospital_admin(
            hospital_code="HOSP-B",
            hospital_name="Hospital Beta",
            login_id="ADMIN-ST-B",
            full_name="Admin Storage B",
            password="AdminStorageB#2026!",
            database_url=db_url,
        )

        token_a = _login_bearer(
            client, hospital_id="ADMIN-ST-A", password="AdminStorageA#2026!", hospital_code="RG-CLINIC"
        )
        token_b = _login_bearer(
            client, hospital_id="ADMIN-ST-B", password="AdminStorageB#2026!", hospital_code="HOSP-B"
        )
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        pat_a = client.post(
            "/patients",
            headers=headers_a,
            json={"hospital_patient_id": "MRN-ST-001", "full_name": "Synthetic Storage Patient"},
        ).json()

        # 1. /predict with patient_id uploads original + Grad-CAM into private hospital storage
        pred = client.post(
            "/predict",
            params={"patient_id": pat_a["id"], "eye": "Right Eye (OD)", "include_gradcam": "true"},
            headers=headers_a,
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert pred.status_code == 200, pred.text
        sc_id = pred.json()["screening_record_id"]
        assert sc_id is not None

        rec = client.get(f"/screenings/{sc_id}", headers=headers_a).json()
        expected_prefix = f"hospitals/{hosp_a_id}/patients/{pat_a['id']}/screenings/{sc_id}/"
        assert rec["original_image_storage_ref"] == f"{expected_prefix}original.png"
        assert rec["gradcam_storage_ref"] == f"{expected_prefix}gradcam.png"
        assert rec["report_storage_ref"] is None

        # 2. Signed URL access for original and Grad-CAM works and enforces private Cache-Control
        signed_orig = client.get(
            f"/screenings/{sc_id}/artifacts/original",
            params={"expires_in": 120},
            headers=headers_a,
        )
        assert signed_orig.status_code == 200
        signed_body = signed_orig.json()
        assert signed_body["expires_in"] == 120
        assert "/storage/signed?token=" in signed_body["signed_url"]

        fetched_orig = client.get(signed_body["signed_url"])
        assert fetched_orig.status_code == 200
        assert fetched_orig.content == png_bytes
        assert "no-store" in fetched_orig.headers.get("cache-control", "").lower()

        # Tampered signed token rejected with 403
        tampered_url = signed_body["signed_url"] + "tampered"
        assert client.get(tampered_url).status_code == 403

        # Direct authenticated /content stream works
        stream_cam = client.get(f"/screenings/{sc_id}/artifacts/gradcam/content", headers=headers_a)
        assert stream_cam.status_code == 200
        assert stream_cam.headers["content-type"].startswith("image/png")

        # Missing report artifact returns 404 before upload
        assert client.get(f"/screenings/{sc_id}/artifacts/report", headers=headers_a).status_code == 404

        # 3. Upload PDF report -> rejects invalid MIME / invalid magic bytes / accepts valid PDF
        assert (
            client.post(
                f"/screenings/{sc_id}/report",
                headers=headers_a,
                files={"file": ("not_pdf.txt", b"hello", "text/plain")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/screenings/{sc_id}/report",
                headers=headers_a,
                files={"file": ("fake.pdf", b"not-a-real-pdf", "application/pdf")},
            ).status_code
            == 400
        )
        pdf_up = client.post(
            f"/screenings/{sc_id}/report",
            headers=headers_a,
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        )
        assert pdf_up.status_code == 200, pdf_up.text
        report_ref_v1 = pdf_up.json()["report_storage_ref"]
        assert report_ref_v1.startswith(f"{expected_prefix}report/")
        assert report_ref_v1.endswith(".pdf")

        signed_pdf = client.get(f"/screenings/{sc_id}/artifacts/report", headers=headers_a)
        assert signed_pdf.status_code == 200
        pdf_dl = client.get(signed_pdf.json()["signed_url"])
        assert pdf_dl.status_code == 200
        assert pdf_dl.content == pdf_bytes

        # 4. Unauthenticated and cross-hospital access strictly rejected
        with TestClient(app) as unauth_client:
            assert unauth_client.get(f"/screenings/{sc_id}/artifacts/original").status_code == 401
        assert client.get(f"/screenings/{sc_id}/artifacts/original", headers=headers_b).status_code == 404
        assert (
            client.get(f"/screenings/{sc_id}/artifacts/original/content", headers=headers_b).status_code
            == 404
        )
        assert (
            client.post(
                f"/screenings/{sc_id}/report",
                headers=headers_b,
                files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            ).status_code
            == 404
        )

        # 5. Cookie-authenticated PDF report upload requires CSRF header
        cookie_client = TestClient(app)
        with cookie_client:
            assert (
                cookie_client.post(
                    "/auth/login",
                    json={
                        "hospital_id": "ADMIN-ST-A",
                        "password": "AdminStorageA#2026!",
                        "hospital_code": "RG-CLINIC",
                    },
                ).status_code
                == 200
            )
            assert (
                cookie_client.post(
                    f"/screenings/{sc_id}/report",
                    files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
                ).status_code
                == 403
            )
            assert (
                cookie_client.post(
                    f"/screenings/{sc_id}/report",
                    headers={CSRF_HEADER_NAME: CSRF_HEADER_EXPECTED},
                    files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
                ).status_code
                == 200
            )

        # 6. Out-of-band missing file on storage returns 404 cleanly
        app.state.storage.delete_object(rec["original_image_storage_ref"])
        assert client.get(f"/screenings/{sc_id}/artifacts/original", headers=headers_a).status_code == 404
        assert (
            client.get(f"/screenings/{sc_id}/artifacts/original/content", headers=headers_a).status_code
            == 404
        )


def test_atomic_orphan_cleanup_on_upload_and_db_failure(tmp_path: Path, monkeypatch) -> None:
    import backend.main as backend_main

    storage_dir = tmp_path / "orphan_check_storage"
    app, db_url, _ = _create_stepc_app(
        tmp_path,
        storage_backend=LocalPrivateStorageBackend(
            root_dir=storage_dir, signing_secret=TEST_JWT_SECRET
        ),
    )
    png_bytes = _make_synthetic_png()

    with TestClient(app) as client:
        bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-CLEAN",
            full_name="Admin Clean",
            password="AdminCleanPass#2026!",
            database_url=db_url,
        )
        token = _login_bearer(
            client, hospital_id="ADMIN-CLEAN", password="AdminCleanPass#2026!", hospital_code="RG-CLINIC"
        )
        headers = {"Authorization": f"Bearer {token}"}
        pat = client.post(
            "/patients",
            headers=headers,
            json={"hospital_patient_id": "MRN-CLN-1", "full_name": "Cleanup Patient"},
        ).json()

        # Case A: Upload fails on second artifact (Grad-CAM) -> original file cleaned up, 0 DB rows
        orig_upload = app.state.storage.upload_bytes
        call_count = {"n": 0}

        def _fail_second_upload(object_path: str, data: bytes, content_type: str) -> str:
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise StorageError("Simulated storage outage")
            return orig_upload(object_path, data, content_type)

        monkeypatch.setattr(app.state.storage, "upload_bytes", _fail_second_upload)
        r_up_fail = client.post(
            "/predict",
            params={"patient_id": pat["id"], "include_gradcam": "true"},
            headers=headers,
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert r_up_fail.status_code == 500
        assert r_up_fail.json()["detail"] == "Failed to store screening artifacts."
        assert list(storage_dir.rglob("*.*")) == []

        # Case B: Uploads succeed, DB commit fails -> both uploaded files cleaned up, 0 DB rows
        monkeypatch.setattr(app.state.storage, "upload_bytes", orig_upload)

        def _fail_db(*args, **kwargs):
            raise RuntimeError("Simulated DB failure")

        monkeypatch.setattr(backend_main, "create_screening_from_prediction", _fail_db)
        r_db_fail = client.post(
            "/predict",
            params={"patient_id": pat["id"], "include_gradcam": "true"},
            headers=headers,
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert r_db_fail.status_code == 500
        assert r_db_fail.json()["detail"] == "Failed to persist screening record."
        assert list(storage_dir.rglob("*.*")) == []

        engine = create_db_engine(db_url)
        with create_session_factory(engine)() as db:
            assert db.execute(select(func.count(ScreeningRecord.id))).scalar_one() == 0
        engine.dispose()


def test_supabase_storage_backend_rest_contract_with_mock_transport() -> None:
    stored: dict[str, tuple[bytes, str]] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-service-role-key"
        assert request.headers.get("apikey") == "test-service-role-key"
        path = request.url.path

        if request.method == "POST" and path.startswith("/storage/v1/object/sign/retinaguard-private/"):
            obj = path.removeprefix("/storage/v1/object/sign/retinaguard-private/")
            if obj not in stored:
                return httpx.Response(404, json={"error": "not_found"})
            body = json.loads(request.content.decode("utf-8"))
            assert body["expiresIn"] == 180
            return httpx.Response(200, json={"signedURL": f"/object/sign/retinaguard-private/{obj}?token=abc"})

        if request.method == "POST" and path.startswith("/storage/v1/object/retinaguard-private/"):
            obj = path.removeprefix("/storage/v1/object/retinaguard-private/")
            stored[obj] = (request.content, request.headers.get("Content-Type", "application/octet-stream"))
            return httpx.Response(200, json={"Key": f"retinaguard-private/{obj}"})

        if request.method == "GET" and path.startswith("/storage/v1/object/authenticated/retinaguard-private/"):
            obj = path.removeprefix("/storage/v1/object/authenticated/retinaguard-private/")
            if obj not in stored:
                return httpx.Response(404, json={"error": "not_found"})
            data, ctype = stored[obj]
            return httpx.Response(200, content=data, headers={"Content-Type": ctype})

        if request.method == "DELETE" and path == "/storage/v1/object/retinaguard-private":
            body = json.loads(request.content.decode("utf-8"))
            for prefix in body.get("prefixes", []):
                stored.pop(prefix, None)
            return httpx.Response(200, json=[])

        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    backend = SupabaseStorageBackend(
        supabase_url="https://example.supabase.co",
        service_role_key="test-service-role-key",
        bucket="retinaguard-private",
        http_client=mock_client,
    )

    obj_path = "hospitals/h1/patients/p1/screenings/s1/original.png"
    backend.upload_bytes(obj_path, b"png-bytes", "image/png")

    signed_url, ttl = backend.create_signed_url(obj_path, expires_in_seconds=180)
    assert ttl == 180
    assert signed_url.startswith("https://example.supabase.co/storage/v1/object/sign/retinaguard-private/")

    data, ctype = backend.download_bytes(obj_path)
    assert data == b"png-bytes"
    assert ctype == "image/png"

    backend.delete_object(obj_path)
    with pytest.raises(StorageObjectNotFoundError):
        backend.download_bytes(obj_path)
    mock_client.close()


@pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="Live Supabase credentials are not configured in this environment.",
)
def test_live_supabase_private_storage_roundtrip() -> None:
    backend = SupabaseStorageBackend(
        supabase_url=os.environ["SUPABASE_URL"],
        service_role_key=os.environ["SUPABASE_SERVICE_ROLE_KEY"],
        bucket=os.environ.get("SUPABASE_STORAGE_BUCKET", "retinaguard-private"),
    )
    obj_path = "hospitals/smoke/patients/smoke/screenings/smoke/report.pdf"
    try:
        backend.upload_bytes(obj_path, _make_synthetic_pdf(), "application/pdf")
        signed_url, ttl = backend.create_signed_url(obj_path, expires_in_seconds=60)
        assert signed_url.startswith("https://")
        assert ttl == 60
    finally:
        backend.delete_object(obj_path)



def test_production_storage_fails_closed_without_supabase(tmp_path: Path, monkeypatch) -> None:
    from backend.storage import StorageNotConfiguredError, create_storage_backend

    monkeypatch.delenv("RETINAGUARD_STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)

    # 1. Production with no Supabase credentials -> fails closed
    with pytest.raises(StorageNotConfiguredError):
        create_storage_backend(env="production", signing_secret=TEST_JWT_SECRET)

    # 2. Production explicitly configured for local storage -> fails closed
    monkeypatch.setenv("RETINAGUARD_STORAGE_BACKEND", "local")
    with pytest.raises(StorageNotConfiguredError):
        create_storage_backend(env="production", signing_secret=TEST_JWT_SECRET)

    # 3. Production with incomplete or non-HTTPS Supabase credentials -> fails closed
    monkeypatch.delenv("RETINAGUARD_STORAGE_BACKEND", raising=False)
    monkeypatch.setenv("SUPABASE_URL", "https://prod.supabase.co")
    with pytest.raises(StorageNotConfiguredError):
        create_storage_backend(env="production", signing_secret=TEST_JWT_SECRET)

    monkeypatch.setenv("SUPABASE_URL", "http://insecure.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-key")
    with pytest.raises(StorageNotConfiguredError):
        create_storage_backend(env="production", signing_secret=TEST_JWT_SECRET)

    # 4. Valid production HTTPS Supabase configuration succeeds
    monkeypatch.setenv("SUPABASE_URL", "https://prod.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-key")
    prod_backend = create_storage_backend(env="production", signing_secret=TEST_JWT_SECRET)
    assert isinstance(prod_backend, SupabaseStorageBackend)

    # 5. Development local storage remains functional
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    dev_backend = create_storage_backend(
        env="development",
        signing_secret=TEST_JWT_SECRET,
        local_root_dir=tmp_path / "dev_storage",
    )
    assert isinstance(dev_backend, LocalPrivateStorageBackend)


def test_exact_artifact_ownership_and_confused_deputy_prevention(tmp_path: Path) -> None:
    from backend.storage import validate_screening_artifact_path

    # Unit checks on centralized validator
    valid_orig = "hospitals/h1/patients/p1/screenings/s1/original.png"
    valid_cam = "hospitals/h1/patients/p1/screenings/s1/gradcam.png"
    valid_rep = "hospitals/h1/patients/p1/screenings/s1/report/abcd1234efgh.pdf"

    assert (
        validate_screening_artifact_path(
            valid_orig,
            expected_hospital_id="h1",
            expected_patient_id="p1",
            expected_screening_id="s1",
            artifact_kind="original",
        )
        == valid_orig
    )
    assert (
        validate_screening_artifact_path(
            valid_cam,
            expected_hospital_id="h1",
            expected_patient_id="p1",
            expected_screening_id="s1",
            artifact_kind="gradcam",
        )
        == valid_cam
    )
    assert (
        validate_screening_artifact_path(
            valid_rep,
            expected_hospital_id="h1",
            expected_patient_id="p1",
            expected_screening_id="s1",
            artifact_kind="report",
        )
        == valid_rep
    )

    # Reject wrong hospital, wrong patient, wrong screening, and wrong artifact kind
    invalid_cases = [
        ("hospitals/h2/patients/p1/screenings/s1/gradcam.png", "gradcam"),
        ("hospitals/h1/patients/p2/screenings/s1/gradcam.png", "gradcam"),
        ("hospitals/h1/patients/p1/screenings/s2/gradcam.png", "gradcam"),
        ("hospitals/h1/patients/p1/screenings/s1/original.png", "gradcam"),
        ("hospitals/h1/patients/p1/screenings/s1/gradcam.png", "report"),
        ("hospitals/h1/patients/p1/screenings/s1/report/abcd1234.pdf", "original"),
    ]
    for bad_path, kind in invalid_cases:
        with pytest.raises(StoragePathError):
            validate_screening_artifact_path(
                bad_path,
                expected_hospital_id="h1",
                expected_patient_id="p1",
                expected_screening_id="s1",
                artifact_kind=kind,
            )

    # End-to-end confused deputy check: even if DB row is tampered to point to another screening
    # in the same hospital, GET /screenings/{A}/artifacts/gradcam returns 403
    app, db_url, _ = _create_stepc_app(tmp_path)
    png_bytes = _make_synthetic_png()
    with TestClient(app) as client:
        hosp_id, _ = bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-CD",
            full_name="Admin CD",
            password="AdminCdPass#2026!",
            database_url=db_url,
        )
        token = _login_bearer(
            client, hospital_id="ADMIN-CD", password="AdminCdPass#2026!", hospital_code="RG-CLINIC"
        )
        headers = {"Authorization": f"Bearer {token}"}
        pat = client.post(
            "/patients",
            headers=headers,
            json={"hospital_patient_id": "MRN-CD-1", "full_name": "Patient CD"},
        ).json()

        sc_a = client.post(
            "/predict",
            params={"patient_id": pat["id"], "include_gradcam": "true"},
            headers=headers,
            files={"file": ("a.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]
        sc_b = client.post(
            "/predict",
            params={"patient_id": pat["id"], "include_gradcam": "true"},
            headers=headers,
            files={"file": ("b.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]

        # Tamper sc_a.gradcam_storage_ref in DB to point to sc_b's gradcam
        engine = create_db_engine(db_url)
        with create_session_factory(engine)() as db:
            row_a = db.get(ScreeningRecord, sc_a)
            assert row_a is not None
            row_a.gradcam_storage_ref = (
                f"hospitals/{hosp_id}/patients/{pat['id']}/screenings/{sc_b}/gradcam.png"
            )
            db.commit()
        engine.dispose()

        assert client.get(f"/screenings/{sc_a}/artifacts/gradcam", headers=headers).status_code == 403


def test_versioned_pdf_replacement_rollback_and_sanitized_cleanup_logging(
    tmp_path: Path,
    monkeypatch,
    caplog,
) -> None:
    import logging
    from sqlalchemy.orm import Session

    app, db_url, storage_dir = _create_stepc_app(tmp_path)
    png_bytes = _make_synthetic_png()
    pdf_v1 = b"%PDF-1.4\n%version-1\n%%EOF\n"
    pdf_v2 = b"%PDF-1.4\n%version-2\n%%EOF\n"
    pdf_v3 = b"%PDF-1.4\n%version-3\n%%EOF\n"

    with TestClient(app) as client:
        bootstrap_first_hospital_admin(
            hospital_code="RG-CLINIC",
            hospital_name="Hospital Alpha",
            login_id="ADMIN-REP",
            full_name="Admin Rep",
            password="AdminRepPass#2026!",
            database_url=db_url,
        )
        token = _login_bearer(
            client, hospital_id="ADMIN-REP", password="AdminRepPass#2026!", hospital_code="RG-CLINIC"
        )
        headers = {"Authorization": f"Bearer {token}"}
        pat = client.post(
            "/patients",
            headers=headers,
            json={"hospital_patient_id": "MRN-REP-1", "full_name": "Report Patient"},
        ).json()
        sc_id = client.post(
            "/predict",
            params={"patient_id": pat["id"], "include_gradcam": "true"},
            headers=headers,
            files={"file": ("eye.png", png_bytes, "image/png")},
        ).json()["screening_record_id"]

        # Missing Content-Type rejected (400)
        assert (
            client.post(
                f"/screenings/{sc_id}/report",
                headers=headers,
                files={"file": ("report.pdf", pdf_v1, "")},
            ).status_code
            == 400
        )

        # 1. First report upload succeeds
        up1 = client.post(
            f"/screenings/{sc_id}/report",
            headers=headers,
            files={"file": ("report.pdf", pdf_v1, "application/pdf")},
        )
        assert up1.status_code == 200
        ref1 = up1.json()["report_storage_ref"]
        assert "/report/" in ref1

        # 2. Replacement upload fails in storage -> v1 stays intact
        orig_upload = app.state.storage.upload_bytes

        def _fail_upload(*args, **kwargs):
            raise StorageError("Simulated storage outage")

        monkeypatch.setattr(app.state.storage, "upload_bytes", _fail_upload)
        assert (
            client.post(
                f"/screenings/{sc_id}/report",
                headers=headers,
                files={"file": ("report.pdf", pdf_v2, "application/pdf")},
            ).status_code
            == 500
        )
        monkeypatch.setattr(app.state.storage, "upload_bytes", orig_upload)
        dl1 = client.get(f"/screenings/{sc_id}/artifacts/report/content", headers=headers)
        assert dl1.status_code == 200
        assert dl1.content == pdf_v1

        # 3. Replacement DB commit fails -> v2 cleaned up, v1 remains intact and downloadable
        orig_commit = Session.commit

        def _fail_commit(self):
            raise RuntimeError("Simulated DB commit error")

        monkeypatch.setattr(Session, "commit", _fail_commit)
        r_db_fail = client.post(
            f"/screenings/{sc_id}/report",
            headers=headers,
            files={"file": ("report.pdf", pdf_v2, "application/pdf")},
        )
        assert r_db_fail.status_code == 500
        monkeypatch.setattr(Session, "commit", orig_commit)

        dl_still_v1 = client.get(f"/screenings/{sc_id}/artifacts/report/content", headers=headers)
        assert dl_still_v1.status_code == 200
        assert dl_still_v1.content == pdf_v1

        # 4. Replacement succeeds even if best-effort cleanup of old v1 fails (logged safely)
        def _fail_delete(object_path: str):
            raise RuntimeError("Simulated delete error")

        monkeypatch.setattr(app.state.storage, "delete_object", _fail_delete)
        with caplog.at_level(logging.WARNING, logger="retinaguard.storage"):
            up3 = client.post(
                f"/screenings/{sc_id}/report",
                headers=headers,
                files={"file": ("report.pdf", pdf_v3, "application/pdf")},
            )
        assert up3.status_code == 200
        ref3 = up3.json()["report_storage_ref"]
        assert ref3 != ref1
        assert any("cleanup failed" in rec.message.lower() for rec in caplog.records)
        # Ensure sensitive path/patient ID is NOT logged
        assert all(pat["id"] not in rec.message for rec in caplog.records)

        dl3 = client.get(f"/screenings/{sc_id}/artifacts/report/content", headers=headers)
        assert dl3.status_code == 200
        assert dl3.content == pdf_v3


def test_supabase_httpx_error_normalization_and_domain_separated_signed_tokens(
    tmp_path: Path,
) -> None:
    import base64
    import hashlib
    import hmac
    import time
    from backend.storage import derive_local_storage_signing_key

    # 1. Domain-separated key differs from raw JWT secret
    derived = derive_local_storage_signing_key(TEST_JWT_SECRET)
    assert derived != TEST_JWT_SECRET.encode("utf-8")

    # 2. Expired token and raw-JWT-signed token both rejected with 403
    app, db_url, storage_dir = _create_stepc_app(tmp_path)
    png_bytes = _make_synthetic_png()
    with TestClient(app) as client:
        storage: LocalPrivateStorageBackend = app.state.storage
        obj_a = "hospitals/h1/patients/p1/screenings/s1/original.png"
        obj_b = "hospitals/h1/patients/p1/screenings/s2/original.png"
        storage.upload_bytes(obj_a, png_bytes, "image/png")
        storage.upload_bytes(obj_b, b"other-bytes", "image/png")

        # Valid token succeeds and returns only obj_a
        tok_a, _ = storage.create_signed_token(obj_a, expires_in_seconds=60)
        ok_resp = client.get(f"/storage/signed?token={tok_a}")
        assert ok_resp.status_code == 200
        assert ok_resp.content == png_bytes

        # Expired token -> 403
        exp_payload = json.dumps({"p": obj_a, "exp": int(time.time()) - 10}, separators=(",", ":"), sort_keys=True).encode("utf-8")
        exp_b64 = base64.urlsafe_b64encode(exp_payload).decode("ascii").rstrip("=")
        exp_sig = hmac.new(derived, exp_b64.encode("ascii"), hashlib.sha256).hexdigest()
        assert client.get(f"/storage/signed?token={exp_b64}.{exp_sig}").status_code == 403

        # Token signed with raw JWT secret (instead of domain-separated key) -> 403
        raw_payload = json.dumps({"p": obj_a, "exp": int(time.time()) + 60}, separators=(",", ":"), sort_keys=True).encode("utf-8")
        raw_b64 = base64.urlsafe_b64encode(raw_payload).decode("ascii").rstrip("=")
        raw_sig = hmac.new(TEST_JWT_SECRET.encode("utf-8"), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
        assert client.get(f"/storage/signed?token={raw_b64}.{raw_sig}").status_code == 403

    # 3. SupabaseStorageBackend normalizes timeout, connect error, non-JSON, malformed JSON, HTTP 500
    def _timeout_handler(req: httpx.Request):
        raise httpx.ReadTimeout("timed out")

    def _connect_handler(req: httpx.Request):
        raise httpx.ConnectError("connection refused")

    def _non_json_handler(req: httpx.Request):
        return httpx.Response(200, content=b"<html>bad gateway</html>", headers={"Content-Type": "text/html"})

    def _bad_structure_handler(req: httpx.Request):
        return httpx.Response(200, json=["unexpected-list"])

    def _http500_handler(req: httpx.Request):
        return httpx.Response(500, json={"error": "internal"})

    for handler in (_timeout_handler, _connect_handler, _non_json_handler, _bad_structure_handler, _http500_handler):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        sb = SupabaseStorageBackend(
            supabase_url="https://example.supabase.co",
            service_role_key="test-key",
            bucket="retinaguard-private",
            http_client=client,
        )
        with pytest.raises(StorageError):
            sb.create_signed_url("hospitals/h1/patients/p1/screenings/s1/original.png")
        client.close()
