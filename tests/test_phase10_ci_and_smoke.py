"""Phase 10 Step 10.6: GitHub Actions CI, splits ValueError fallback, and deployment smoke-test tests."""

from __future__ import annotations

from pathlib import Path
import sys
import types

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from backend.db import create_db_engine, init_db_schema
from backend.main import create_app
from backend.storage import LocalPrivateStorageBackend
from ml.preprocessing.splits import assign_stratified_group_splits
from scripts.smoke_test_deployment import UNTRUSTED_TEST_ORIGIN, run_smoke_tests

REPO_ROOT = Path(__file__).resolve().parents[1]
STRONG_TEST_SECRET = "phase10-step106-smoke-test-secret-0123456789abcdef"


def test_github_actions_ci_workflow_invariants() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    raw = ci_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    # PyYAML parses top-level `on:` as boolean True or string "on"
    triggers = data.get("on") or data.get(True)
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]
    assert data["permissions"] == {"contents": "read"}

    jobs = data["jobs"]
    assert "backend" in jobs and "frontend" in jobs

    # Backend job checks: CPU-only PyTorch, full offline pytest, no secrets/deploy
    backend_steps_text = "\n".join(str(s.get("run", "")) for s in jobs["backend"]["steps"])
    assert "https://download.pytorch.org/whl/cpu" in backend_steps_text
    assert "pytest tests/ -v" in backend_steps_text
    assert "SUPABASE_SERVICE_ROLE_KEY" not in raw

    # Frontend job checks: npm ci, tsc --noEmit, next build with dummy BACKEND_INTERNAL_URL, leak check
    frontend_steps_text = "\n".join(str(s.get("run", "")) for s in jobs["frontend"]["steps"])
    assert "npm ci" in frontend_steps_text
    assert "tsc --noEmit" in frontend_steps_text
    assert "npm run build" in frontend_steps_text
    assert "ci-dummy-backend.invalid" in raw


def test_splits_falls_back_to_greedy_when_sgkf_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tiny unstratifiable fixtures fall back cleanly when sklearn raises ValueError."""

    class _FakeSGKF:
        def __init__(self, n_splits: int, shuffle: bool = True, random_state: int = 42) -> None:
            self.n_splits = n_splits

        def split(self, X, y, groups):
            raise ValueError(
                f"n_splits={self.n_splits} cannot be greater than the number of members in each class."
            )

    fake_ms = types.ModuleType("sklearn.model_selection")
    fake_ms.StratifiedGroupKFold = _FakeSGKF
    fake_sk = types.ModuleType("sklearn")
    fake_sk.model_selection = fake_ms
    monkeypatch.setitem(sys.modules, "sklearn", fake_sk)
    monkeypatch.setitem(sys.modules, "sklearn.model_selection", fake_ms)

    tiny_records = [
        {"id_code": "a1", "diagnosis": 0, "sha256": "sa1", "dup_group_id": "grp_a"},
        {"id_code": "a2", "diagnosis": 0, "sha256": "sa2", "dup_group_id": "grp_a"},
        {"id_code": "b1", "diagnosis": 1, "sha256": "sb1", "dup_group_id": "grp_b"},
        {"id_code": "c1", "diagnosis": 2, "sha256": "sc1", "dup_group_id": "grp_c"},
        {"id_code": "d1", "diagnosis": 3, "sha256": "sd1", "dup_group_id": "grp_d"},
    ]
    assigned, meta = assign_stratified_group_splits(tiny_records, seed=42)
    by_id = {r["id_code"]: r["split"] for r in assigned}
    assert by_id["a1"] == by_id["a2"]
    assert len(meta["stratification_limitations"]) >= 2


def test_smoke_script_passes_against_hardened_production_fastapi_app(tmp_path: Path) -> None:
    db_file = tmp_path / "smoke_prod.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    eng = create_db_engine(db_url)
    init_db_schema(eng)
    eng.dispose()

    app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        jwt_secret=STRONG_TEST_SECRET,
        require_auth=True,
        env="production",
        cookie_secure=True,
        rate_limit_enabled=False,
        storage_backend=LocalPrivateStorageBackend(
            root_dir=tmp_path / "st", signing_secret=STRONG_TEST_SECRET
        ),
    )

    with TestClient(app, base_url="https://testserver") as tc:
        app.state.predictor.model_loaded_from_checkpoint = True
        exit_code, results = run_smoke_tests(
            "https://testserver",
            http_client=tc,
            expect_production_redaction=True,
            expect_trained_checkpoint=True,
        )
        assert exit_code == 0, results
        assert all(r.passed for r in results)
        assert len(results) == 5


def test_smoke_script_distinguishes_unreachable_from_security_and_readiness_failures() -> None:
    # 1. Unreachable backend -> exit code 2
    def unreachable_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(unreachable_handler)) as client:
        code, results = run_smoke_tests("https://down.example.invalid", http_client=client)
        assert code == 2
        assert results[0].unreachable is True

    # 2. Reachable backend with bad CORS, missing headers, 503 readiness, and 200 unauth /predict -> exit code 1
    def insecure_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health" and request.method == "OPTIONS":
            return httpx.Response(200, headers={"Access-Control-Allow-Origin": UNTRUSTED_TEST_ORIGIN})
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "trained_checkpoint_loaded": True, "checkpoint_path": "/leak/ckpt.pt"},
            )
        if request.url.path == "/health/ready":
            return httpx.Response(503, json={"status": "unavailable", "database": "unavailable"})
        if request.url.path == "/predict":
            return httpx.Response(200, json={"predicted_grade": 0})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(insecure_handler)) as client:
        code, results = run_smoke_tests("https://insecure.example.invalid", http_client=client)
        assert code == 1
        by_name = {r.name: r for r in results}
        assert by_name["health_endpoint"].passed is False
        assert by_name["security_headers"].passed is False
        assert by_name["readiness_endpoint"].passed is False
        assert by_name["unauthenticated_predict_rejected"].passed is False
        assert by_name["cors_rejects_untrusted_origin"].passed is False

    # 3. Refuses plain HTTP URL by default
    with pytest.raises(ValueError, match="Refusing non-HTTPS"):
        run_smoke_tests("http://example.invalid")
