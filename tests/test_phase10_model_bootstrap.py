"""Phase 10 Step 10.2: EfficientNet-B0 checkpoint bootstrap and SHA-256 verification tests.

Strictly offline — uses temporary files and mocked HTTP/storage backends only.
Never contacts live Supabase or modifies the real Baseline V1 checkpoint.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import httpx
import pytest
import torch

from backend.main import create_app
from backend.model_bootstrap import (
    CheckpointConfigurationError,
    CheckpointDownloadError,
    CheckpointIntegrityError,
    compute_file_sha256,
    ensure_verified_checkpoint,
)
from backend.storage import LocalPrivateStorageBackend, SupabaseStorageBackend
from ml.training.model import ModelConfig, build_model, save_model_checkpoint

STRONG_TEST_SECRET = "phase10-step102-bootstrap-test-secret-0123456789abcdef"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _make_mock_supabase_client(
    *,
    payload: bytes | None,
    status_code: int = 200,
    delay_seconds: float = 0.0,
) -> tuple[SupabaseStorageBackend, list[httpx.Request]]:
    recorded: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        if status_code != 200:
            return httpx.Response(status_code=status_code, json={"error": "not_found"})
        return httpx.Response(
            status_code=200,
            content=payload if payload is not None else b"",
            headers={"content-type": "application/octet-stream"},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = SupabaseStorageBackend(
        supabase_url="https://mock.supabase.invalid",
        service_role_key="mock-service-role-key-never-real",
        bucket="retinaguard-private",
        http_client=http_client,
    )
    return backend, recorded


def test_valid_local_checkpoint_skips_remote_download(tmp_path: Path) -> None:
    ckpt_bytes = b"verified-local-checkpoint-bytes"
    expected = _sha256_bytes(ckpt_bytes)
    ckpt_path = tmp_path / "selected_model" / "final_efficientnet_b0.pt"
    ckpt_path.parent.mkdir(parents=True)
    ckpt_path.write_bytes(ckpt_bytes)

    client, recorded = _make_mock_supabase_client(payload=ckpt_bytes)
    resolved = ensure_verified_checkpoint(
        checkpoint_path=ckpt_path,
        expected_sha256=expected,
        storage_client=client,
    )

    assert resolved == ckpt_path
    assert compute_file_sha256(resolved) == expected
    assert len(recorded) == 0  # Zero unnecessary remote downloads


def test_missing_local_checkpoint_bootstraps_atomically_and_cleans_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_bytes = b"remote-baseline-v1-mock-payload" * 100
    expected = _sha256_bytes(ckpt_bytes)
    ckpt_path = tmp_path / "selected_model" / "final_efficientnet_b0.pt"

    client, recorded = _make_mock_supabase_client(payload=ckpt_bytes)
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)

    resolved = ensure_verified_checkpoint(
        checkpoint_path=ckpt_path,
        expected_sha256=expected,
        storage_object="models/final_efficientnet_b0.pt",
        storage_client=client,
    )

    assert resolved == ckpt_path
    assert ckpt_path.is_file()
    assert compute_file_sha256(ckpt_path) == expected
    assert len(recorded) == 1
    assert (
        recorded[0].url.path
        == "/storage/v1/object/authenticated/retinaguard-private/models/final_efficientnet_b0.pt"
    )
    assert recorded[0].headers["authorization"] == "Bearer mock-service-role-key-never-real"

    # Verify atomic replacement from temporary file in destination directory and zero leftover .tmp files
    assert len(replace_calls) == 1
    src_tmp, dst_final = replace_calls[0]
    assert src_tmp.parent == ckpt_path.parent
    assert src_tmp.suffix == ".tmp"
    assert dst_final == ckpt_path
    assert list(ckpt_path.parent.glob("*.tmp")) == []


def test_sha256_mismatch_on_local_and_remote_fails_closed_and_cleans_temp(tmp_path: Path) -> None:
    expected = _sha256_bytes(b"expected-good-checkpoint")

    # 1. Local hash mismatch
    local_bad = tmp_path / "local_bad.pt"
    local_bad.write_bytes(b"tampered-local-bytes")
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 verification failed"):
        ensure_verified_checkpoint(checkpoint_path=local_bad, expected_sha256=expected)

    # 2. Remote hash mismatch -> destination must NOT be created and temp file must be deleted
    remote_dest = tmp_path / "remote_bad" / "final_efficientnet_b0.pt"
    client, recorded = _make_mock_supabase_client(payload=b"tampered-remote-bytes")
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 verification failed"):
        ensure_verified_checkpoint(
            checkpoint_path=remote_dest,
            expected_sha256=expected,
            storage_client=client,
        )
    assert len(recorded) == 1
    assert not remote_dest.exists()
    assert list(remote_dest.parent.glob("*.tmp")) == []


def test_corrupted_or_incomplete_download_fails_closed(tmp_path: Path) -> None:
    expected = _sha256_bytes(b"full-valid-checkpoint-payload")

    # Empty download
    dest_empty = tmp_path / "empty_dl" / "final_efficientnet_b0.pt"
    client_empty, _ = _make_mock_supabase_client(payload=b"")
    with pytest.raises(CheckpointIntegrityError, match="empty or incomplete"):
        ensure_verified_checkpoint(
            checkpoint_path=dest_empty,
            expected_sha256=expected,
            storage_client=client_empty,
        )
    assert not dest_empty.exists()

    # Truncated / incomplete download
    dest_trunc = tmp_path / "trunc_dl" / "final_efficientnet_b0.pt"
    client_trunc, _ = _make_mock_supabase_client(payload=b"full-valid")
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 verification failed"):
        ensure_verified_checkpoint(
            checkpoint_path=dest_trunc,
            expected_sha256=expected,
            storage_client=client_trunc,
        )
    assert not dest_trunc.exists()
    assert list(dest_trunc.parent.glob("*.tmp")) == []

    # Missing remote object (404)
    dest_404 = tmp_path / "missing_remote" / "final_efficientnet_b0.pt"
    client_404, _ = _make_mock_supabase_client(payload=None, status_code=404)
    with pytest.raises(CheckpointDownloadError, match="not found in private storage"):
        ensure_verified_checkpoint(
            checkpoint_path=dest_404,
            expected_sha256=expected,
            storage_client=client_404,
        )
    assert not dest_404.exists()


def test_missing_storage_config_and_service_role_credentials_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_STORAGE_BUCKET",
        "RETINAGUARD_CHECKPOINT_STORAGE_BUCKET",
        "RETINAGUARD_CHECKPOINT_STORAGE_OBJECT",
        "RETINAGUARD_CHECKPOINT_SHA256",
    ):
        monkeypatch.delenv(var, raising=False)

    dest = tmp_path / "absent.pt"
    expected = _sha256_bytes(b"any")

    # Invalid SHA-256 format
    with pytest.raises(CheckpointConfigurationError, match="64-character hexadecimal"):
        ensure_verified_checkpoint(checkpoint_path=dest, expected_sha256="not-a-sha256")

    # Missing SUPABASE_URL
    with pytest.raises(CheckpointConfigurationError, match="SUPABASE_URL"):
        ensure_verified_checkpoint(checkpoint_path=dest, expected_sha256=expected)

    # Valid SUPABASE_URL, missing SUPABASE_SERVICE_ROLE_KEY
    with pytest.raises(CheckpointConfigurationError, match="SUPABASE_SERVICE_ROLE_KEY"):
        ensure_verified_checkpoint(
            checkpoint_path=dest,
            expected_sha256=expected,
            supabase_url="https://mock.supabase.invalid",
            service_role_key="",
        )

    # Path traversal in storage object rejected
    with pytest.raises(CheckpointConfigurationError):
        ensure_verified_checkpoint(
            checkpoint_path=dest,
            expected_sha256=expected,
            storage_object="../escape/final_efficientnet_b0.pt",
            supabase_url="https://mock.supabase.invalid",
            service_role_key="mock-key",
        )


def test_concurrent_bootstrap_downloads_only_once(tmp_path: Path) -> None:
    ckpt_bytes = b"concurrent-safe-checkpoint-bytes" * 50
    expected = _sha256_bytes(ckpt_bytes)
    ckpt_path = tmp_path / "concurrent" / "final_efficientnet_b0.pt"

    client, recorded = _make_mock_supabase_client(payload=ckpt_bytes, delay_seconds=0.1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(
                ensure_verified_checkpoint,
                checkpoint_path=ckpt_path,
                expected_sha256=expected,
                storage_client=client,
            )
            for _ in range(4)
        ]
        results = [f.result() for f in futures]

    assert all(r == ckpt_path for r in results)
    assert len(recorded) == 1  # Serialized lock prevented duplicate remote downloads


def test_fastapi_startup_blocks_model_loading_until_checkpoint_verified(tmp_path: Path) -> None:
    # 1. Failed verification MUST abort startup BEFORE RetinaGuardPredictor is instantiated
    bad_dest = tmp_path / "bad_startup" / "final_efficientnet_b0.pt"
    bad_client, _ = _make_mock_supabase_client(payload=b"corrupt-model-bytes")
    expected_good = _sha256_bytes(b"some-other-valid-bytes")

    app_bad = create_app(
        checkpoint_path=str(bad_dest),
        checkpoint_sha256=expected_good,
        checkpoint_storage_client=bad_client,
        allow_untrained_fallback=False,
        database_url=f"sqlite:///{(tmp_path / 'bad_startup.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="production",
        cookie_secure=True,
        storage_backend=LocalPrivateStorageBackend(
            root_dir=tmp_path / "st_bad", signing_secret=STRONG_TEST_SECRET
        ),
    )

    with patch("backend.main.RetinaGuardPredictor") as mock_predictor:
        with pytest.raises(CheckpointIntegrityError):
            with TestClient(app_bad):
                pass
        mock_predictor.assert_not_called()

    # 2. Valid bootstrapped PyTorch checkpoint loads cleanly and serves /health
    torch.manual_seed(0)
    src_ckpt = tmp_path / "source_valid.pt"
    model = build_model(ModelConfig(architecture="efficientnet_b0", pretrained=False))
    save_model_checkpoint(
        model,
        src_ckpt,
        epoch=1,
        metrics={"macro_f1": 0.5},
    )
    valid_bytes = src_ckpt.read_bytes()
    valid_sha = _sha256_bytes(valid_bytes)

    dest_ckpt = tmp_path / "bootstrapped" / "final_efficientnet_b0.pt"
    good_client, recorded = _make_mock_supabase_client(payload=valid_bytes)

    app_good = create_app(
        checkpoint_path=str(dest_ckpt),
        checkpoint_sha256=valid_sha,
        checkpoint_storage_client=good_client,
        allow_untrained_fallback=False,
        database_url=f"sqlite:///{(tmp_path / 'good_startup.db').as_posix()}",
        jwt_secret=STRONG_TEST_SECRET,
        env="test",
        cookie_secure=False,
        storage_dir=str(tmp_path / "st_good"),
    )

    with TestClient(app_good) as client:
        assert len(recorded) == 1
        assert dest_ckpt.is_file()
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["trained_checkpoint_loaded"] is True
