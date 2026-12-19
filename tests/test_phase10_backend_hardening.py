"""Phase 10 Step 10.1: Backend production hardening tests.

Covers:
- Production startup gating (no create_all or default hospital in production; preserved in dev/test)
- HTTP security headers & HTTPS-only HSTS in production
- In-memory IP rate limiting (429 + Retry-After, proxy header trust gating, test disablement)
- Structured JSON logging & sanitized unhandled exception responses
- Production /health checkpoint_path redaction & /health/ready DB probe (200 / 503)
- Cookie SameSite validation & Secure requirement
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect

from backend.auth import (
    clear_auth_cookie,
    get_cookie_samesite,
    set_auth_cookie,
    validate_runtime_security_config,
)
from backend.db import create_db_engine, init_db_schema
from backend.main import create_app
from backend.security_middleware import LOGGER_NAME, RateLimitRule
from backend.storage import LocalPrivateStorageBackend

STRONG_TEST_SECRET = "phase10-hardening-strong-test-secret-0123456789abcdef"


def _make_local_storage(tmp_path: Path) -> LocalPrivateStorageBackend:
    return LocalPrivateStorageBackend(
        root_dir=tmp_path / "private_storage",
        signing_secret=STRONG_TEST_SECRET,
    )


def test_production_startup_does_not_create_tables_or_default_hospital(tmp_path: Path) -> None:
    db_file = tmp_path / "prod_empty.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        require_auth=True,
        env="production",
        cookie_secure=True,
        storage_backend=_make_local_storage(tmp_path),
    )

    with TestClient(app) as client:
        # Tables must NOT have been auto-created in production
        insp = inspect(app.state.db_engine)
        assert insp.get_table_names() == []
        # Health still works
        resp = client.get("/health")
        assert resp.status_code == 200


def test_dev_and_test_startup_still_initialize_schema_and_default_hospital(tmp_path: Path) -> None:
    for mode in ("development", "test"):
        db_file = tmp_path / f"{mode}.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        app = create_app(
            checkpoint_path=str(tmp_path / "missing.pt"),
            allow_untrained_fallback=True,
            database_url=db_url,
            jwt_secret=STRONG_TEST_SECRET,
            require_auth=True,
            env=mode,
            cookie_secure=False,
            storage_dir=str(tmp_path / f"storage_{mode}"),
        )
        with TestClient(app) as client:
            insp = inspect(app.state.db_engine)
            assert "hospitals" in insp.get_table_names()
            assert "doctors" in insp.get_table_names()
            assert client.get("/health").status_code == 200


def test_security_headers_and_production_https_only_hsts(tmp_path: Path) -> None:
    # Development: baseline security headers present, no HSTS even over https
    dev_app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=f"sqlite:///{(tmp_path / 'dev_hdr.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="development",
        cookie_secure=False,
        storage_dir=str(tmp_path / "dev_storage"),
    )
    with TestClient(dev_app, base_url="https://testserver") as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert "strict-transport-security" not in r.headers

    # Production without proxy trust: forged X-Forwarded-Proto must NOT trigger HSTS on plain HTTP
    prod_no_proxy = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=f"sqlite:///{(tmp_path / 'prod_hdr1.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="production",
        cookie_secure=True,
        trust_proxy_headers=False,
        storage_backend=_make_local_storage(tmp_path),
    )
    with TestClient(prod_no_proxy, base_url="http://testserver") as client:
        r = client.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert r.status_code == 200
        assert "strict-transport-security" not in r.headers

    # Production with direct HTTPS or trusted HTTPS proxy -> HSTS emitted
    prod_with_proxy = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=f"sqlite:///{(tmp_path / 'prod_hdr2.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="production",
        cookie_secure=True,
        trust_proxy_headers=True,
        storage_backend=_make_local_storage(tmp_path),
    )
    with TestClient(prod_with_proxy, base_url="http://testserver") as client:
        r = client.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert r.status_code == 200
        assert r.headers["strict-transport-security"] == "max-age=31536000; includeSubDomains"


def test_rate_limiting_enforces_429_retry_after_and_proxy_trust(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'rl.db').as_posix()}"
    tight_rules = {
        ("POST", "/auth/login"): RateLimitRule(max_requests=2, window_seconds=60),
        ("POST", "/auth/register"): RateLimitRule(max_requests=1, window_seconds=60),
        ("POST", "/predict"): RateLimitRule(max_requests=1, window_seconds=60),
    }

    # trust_proxy_headers=False -> forged X-Forwarded-For cannot bypass rate limit
    app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        env="development",
        cookie_secure=False,
        rate_limit_enabled=True,
        rate_limit_overrides=tight_rules,
        trust_proxy_headers=False,
        storage_dir=str(tmp_path / "rl_storage"),
    )
    with TestClient(app) as client:
        login_payload = {"email": "unknown@example.com", "password": "WrongPassword123!"}
        r1 = client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "1.1.1.1"})
        r2 = client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "2.2.2.2"})
        r3 = client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "3.3.3.3"})
        assert r1.status_code == 401
        assert r2.status_code == 401
        assert r3.status_code == 429
        assert int(r3.headers["retry-after"]) >= 1
        assert r3.headers["x-content-type-options"] == "nosniff"

        # /auth/register limit (1/60)
        reg_payload = {
            "full_name": "Dr. Rate Limit",
            "email": "ratelimit@example.com",
            "hospital_code": "RG-CLINIC",
            "password": "StrongPassword#123",
        }
        reg1 = client.post("/auth/register", json=reg_payload)
        reg2 = client.post("/auth/register", json=reg_payload)
        assert reg1.status_code == 201
        assert reg2.status_code == 429
        assert int(reg2.headers["retry-after"]) >= 1

        # /predict limit (1/60)
        p1 = client.post("/predict")
        p2 = client.post("/predict")
        assert p1.status_code != 429
        assert p2.status_code == 429
        assert int(p2.headers["retry-after"]) >= 1

    # trust_proxy_headers=True -> distinct X-Forwarded-For IPs get separate buckets
    app_trusted = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        env="development",
        cookie_secure=False,
        rate_limit_enabled=True,
        rate_limit_overrides={("POST", "/auth/login"): RateLimitRule(max_requests=1, window_seconds=60)},
        trust_proxy_headers=True,
        storage_dir=str(tmp_path / "rl_storage2"),
    )
    with TestClient(app_trusted) as client:
        login_payload = {"email": "unknown@example.com", "password": "WrongPassword123!"}
        assert client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 401
        assert client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "10.0.0.2"}).status_code == 401
        assert client.post("/auth/login", json=login_payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 429

    # Test environment disables rate limiting by default
    app_test_default = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        env="test",
        cookie_secure=False,
        rate_limit_overrides={("POST", "/auth/login"): RateLimitRule(max_requests=1, window_seconds=60)},
        storage_dir=str(tmp_path / "rl_storage3"),
    )
    with TestClient(app_test_default) as client:
        login_payload = {"email": "unknown@example.com", "password": "WrongPassword123!"}
        assert client.post("/auth/login", json=login_payload).status_code == 401
        assert client.post("/auth/login", json=login_payload).status_code == 401


def test_sanitized_unhandled_exception_and_structured_json_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=f"sqlite:///{(tmp_path / 'err.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="test",
        cookie_secure=False,
        storage_dir=str(tmp_path / "err_storage"),
    )

    @app.get("/_test_boom")
    def _boom():
        raise RuntimeError("SECRET_DB_PASSWORD=supersecret /var/secrets/key.pem")

    logger = logging.getLogger(LOGGER_NAME)
    captured_records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record.getMessage())

    handler = _ListHandler()
    logger.addHandler(handler)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/_test_boom")
            assert resp.status_code == 500
            body = resp.json()
            assert body == {"detail": "An internal server error occurred."}
            assert "supersecret" not in resp.text
            assert "/var/secrets/key.pem" not in resp.text
            assert "Traceback" not in resp.text
            assert resp.headers["x-content-type-options"] == "nosniff"
    finally:
        logger.removeHandler(handler)

    # Verify emitted logs are valid JSON and never contain the secret or path
    assert len(captured_records) >= 1
    parsed = [json.loads(line) for line in captured_records]
    assert any(entry.get("event") == "unhandled_exception" and entry.get("error_type") == "RuntimeError" for entry in parsed)
    for line in captured_records:
        assert "supersecret" not in line
        assert "/var/secrets/key.pem" not in line


def test_health_redacts_checkpoint_path_in_production_and_readiness_checks_db(tmp_path: Path) -> None:
    db_file = tmp_path / "ready.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    # Pre-initialize schema as Alembic would in production
    engine = create_db_engine(db_url)
    init_db_schema(engine)
    engine.dispose()

    prod_app = create_app(
        checkpoint_path=str(tmp_path / "secret_dir" / "final_efficientnet_b0.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        env="production",
        cookie_secure=True,
        storage_backend=_make_local_storage(tmp_path),
    )

    with TestClient(prod_app) as client:
        # Simulate loaded checkpoint to confirm production hides checkpoint_path
        prod_app.state.predictor.model_loaded_from_checkpoint = True
        prod_app.state.predictor.checkpoint_path = tmp_path / "secret_dir" / "final_efficientnet_b0.pt"

        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["trained_checkpoint_loaded"] is True
        assert hdata["checkpoint_path"] is None
        assert "secret_dir" not in health.text

        # Readiness succeeds with healthy DB
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "database": "connected"}

        # Readiness returns 503 without leaking credentials when DB fails
        broken_engine = MagicMock()
        broken_engine.connect.side_effect = RuntimeError("postgresql://user:LEAKED_PW@host:5432/db failed")
        original_engine = prod_app.state.db_engine
        prod_app.state.db_engine = broken_engine
        try:
            unready = client.get("/health/ready")
            assert unready.status_code == 503
            assert unready.json() == {"status": "unavailable", "database": "unavailable"}
            assert "LEAKED_PW" not in unready.text
            assert "postgresql://" not in unready.text
        finally:
            prod_app.state.db_engine = original_engine


def test_cookie_samesite_validation_and_secure_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETINAGUARD_COOKIE_SAMESITE", raising=False)
    assert get_cookie_samesite() == "lax"
    assert get_cookie_samesite("none") == "none"

    with pytest.raises(RuntimeError, match="Invalid RETINAGUARD_COOKIE_SAMESITE"):
        get_cookie_samesite("strict")

    # SameSite=None without Secure must fail closed
    with pytest.raises(RuntimeError, match="requires Secure cookies"):
        validate_runtime_security_config(
            env="development",
            require_auth=True,
            jwt_secret=STRONG_TEST_SECRET,
            cookie_secure=False,
            cors_origins=["http://localhost:3000"],
            cookie_samesite="none",
        )

    # SameSite=None WITH Secure succeeds
    secret = validate_runtime_security_config(
        env="production",
        require_auth=True,
        jwt_secret=STRONG_TEST_SECRET,
        cookie_secure=True,
        cors_origins=["https://retinaguard.vercel.app"],
        cookie_samesite="none",
    )
    assert secret == STRONG_TEST_SECRET

    # Verify set_auth_cookie and clear_auth_cookie enforce Secure when SameSite=None
    from fastapi import Response as FastAPIResponse

    resp_bad = FastAPIResponse()
    with pytest.raises(RuntimeError, match="requires Secure cookies"):
        set_auth_cookie(resp_bad, "tok", 60, secure=False, samesite="none")

    resp_ok = FastAPIResponse()
    set_auth_cookie(resp_ok, "tok", 60, secure=True, samesite="none")
    set_cookie_hdr = resp_ok.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie_hdr
    assert "secure" in set_cookie_hdr
    assert "samesite=none" in set_cookie_hdr

    resp_clr = FastAPIResponse()
    clear_auth_cookie(resp_clr, secure=True, samesite="none")
    clr_hdr = resp_clr.headers.get("set-cookie", "").lower()
    assert "httponly" in clr_hdr
    assert "secure" in clr_hdr
    assert "samesite=none" in clr_hdr
