"""Phase 10 Step 10.3: Docker, Render blueprint, and CPU runtime thread configuration tests."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from backend.main import configure_cpu_runtime_threads
from backend.model_bootstrap import BASELINE_V1_CHECKPOINT_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_configure_cpu_runtime_threads_valid_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETINAGUARD_TORCH_NUM_THREADS", "1")
    monkeypatch.setenv("RETINAGUARD_OPENCV_NUM_THREADS", "1")
    applied = configure_cpu_runtime_threads()
    assert applied == {"torch_threads": 1, "opencv_threads": 1}

    monkeypatch.setenv("RETINAGUARD_TORCH_NUM_THREADS", "0")
    with pytest.raises(RuntimeError, match="RETINAGUARD_TORCH_NUM_THREADS"):
        configure_cpu_runtime_threads()

    monkeypatch.setenv("RETINAGUARD_TORCH_NUM_THREADS", "1")
    monkeypatch.setenv("RETINAGUARD_OPENCV_NUM_THREADS", "-1")
    with pytest.raises(RuntimeError, match="RETINAGUARD_OPENCV_NUM_THREADS"):
        configure_cpu_runtime_threads()


def test_dockerfile_and_dockerignore_security_and_cpu_invariants() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "USER retinaguard" in dockerfile
    assert "--workers 1" in dockerfile
    assert "${PORT:-8000}" in dockerfile
    assert "OMP_NUM_THREADS=1" in dockerfile
    assert "MALLOC_ARENA_MAX=2" in dockerfile
    assert "final_efficientnet_b0.pt" not in dockerfile
    assert ".env" not in dockerfile

    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for required_ignore in (".env", "artifacts/", "*.pt", "frontend/", "data/", ".planning/"):
        assert required_ignore in dockerignore


def test_render_yaml_blueprint_is_safe_and_has_no_hardcoded_secrets() -> None:
    raw = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert "databases" not in data
    services = data.get("services") or []
    assert len(services) == 1
    svc = services[0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "docker"
    assert svc["dockerfilePath"] == "./Dockerfile"
    assert svc["plan"] == "free"
    assert svc["healthCheckPath"] == "/health"

    env_map = {item["key"]: item for item in svc["envVars"]}
    assert env_map["RETINAGUARD_ENV"]["value"] == "production"
    assert env_map["RETINAGUARD_REQUIRE_AUTH"]["value"] == "true"
    assert env_map["RETINAGUARD_COOKIE_SECURE"]["value"] == "true"
    assert env_map["RETINAGUARD_CHECKPOINT_SHA256"]["value"] == BASELINE_V1_CHECKPOINT_SHA256

    for secret_key in (
        "DATABASE_URL",
        "RETINAGUARD_JWT_SECRET",
        "RETINAGUARD_CORS_ORIGINS",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
    ):
        assert env_map[secret_key].get("sync") is False
        assert "value" not in env_map[secret_key]
