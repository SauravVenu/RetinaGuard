"""Phase 10 Step 10.2: Secure EfficientNet-B0 checkpoint bootstrap and SHA-256 verification.

Ensures the frozen Baseline V1 EfficientNet-B0 checkpoint is present locally and
cryptographically verified before FastAPI loads the PyTorch model:

1. If the checkpoint exists at ``RETINAGUARD_CHECKPOINT_PATH``, computes its
   SHA-256 digest and accepts it only on an exact match against
   ``RETINAGUARD_CHECKPOINT_SHA256`` (defaulting to the frozen Baseline V1 hash).
2. If absent, downloads it server-side from private Supabase Storage using
   ``SUPABASE_SERVICE_ROLE_KEY`` (reusing ``SupabaseStorageBackend``), writes to
   a temporary file in the destination directory, verifies SHA-256 on disk, and
   atomically moves it into place with ``os.replace``.
3. Fails closed on any hash mismatch, empty/corrupted download, or missing
   storage credentials — never loading an unverified checkpoint.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from pathlib import Path
import posixpath
import re
import sys
import tempfile
import threading
from typing import Optional
from urllib.parse import unquote

from backend.security_middleware import emit_json_log
from backend.storage import (
    DEFAULT_STORAGE_BUCKET,
    PrivateStorageBackend,
    SAFE_STORAGE_PATH_PATTERN,
    StorageError,
    StorageNotConfiguredError,
    StorageObjectNotFoundError,
    SupabaseStorageBackend,
)

DEFAULT_CHECKPOINT_PATH = Path("artifacts/selected_model/final_efficientnet_b0.pt")
BASELINE_V1_CHECKPOINT_SHA256 = (
    "38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6"
)
DEFAULT_CHECKPOINT_STORAGE_OBJECT = "models/final_efficientnet_b0.pt"

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


class CheckpointBootstrapError(RuntimeError):
    """Base error raised when checkpoint bootstrap or verification fails."""


class CheckpointConfigurationError(CheckpointBootstrapError):
    """Raised when required checkpoint hash or private storage configuration is missing/invalid."""


class CheckpointIntegrityError(CheckpointBootstrapError):
    """Raised when a local or downloaded checkpoint fails SHA-256 or completeness verification."""


class CheckpointDownloadError(CheckpointBootstrapError):
    """Raised when retrieving the checkpoint from private storage fails."""


def _get_path_lock(target_path: Path) -> threading.Lock:
    resolved = target_path.resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


def compute_file_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def resolve_expected_sha256(explicit: Optional[str] = None) -> str:
    """Resolve and validate the expected 64-character SHA-256 hex digest."""
    raw = (
        explicit
        if explicit is not None
        else os.environ.get("RETINAGUARD_CHECKPOINT_SHA256", BASELINE_V1_CHECKPOINT_SHA256)
    ).strip()
    if not raw:
        raw = BASELINE_V1_CHECKPOINT_SHA256
    if not _SHA256_HEX_RE.fullmatch(raw):
        raise CheckpointConfigurationError(
            "RETINAGUARD_CHECKPOINT_SHA256 must be a valid 64-character hexadecimal SHA-256 digest."
        )
    return raw.upper()


def _validate_checkpoint_object_path(raw: str) -> str:
    """Validate a private storage object path for model checkpoints (no traversal or URLs)."""
    cleaned = raw.strip()
    if not cleaned:
        raise CheckpointConfigurationError(
            "RETINAGUARD_CHECKPOINT_STORAGE_OBJECT must not be empty."
        )
    decoded_once = unquote(cleaned)
    decoded_twice = unquote(decoded_once)
    for candidate in (cleaned, decoded_once, decoded_twice):
        lower = candidate.lower()
        if (
            "://" in lower
            or lower.startswith(("http:", "https:", "data:", "blob:", "file:", "javascript:"))
            or "\\" in candidate
            or "\x00" in candidate
            or candidate.startswith("/")
            or "//" in candidate
        ):
            raise CheckpointConfigurationError("Invalid checkpoint storage object path format.")
        if any(seg in ("", ".", "..") for seg in candidate.split("/")):
            raise CheckpointConfigurationError("Path traversal segments are prohibited in checkpoint storage path.")
    if not SAFE_STORAGE_PATH_PATTERN.match(cleaned):
        raise CheckpointConfigurationError("Checkpoint storage object path contains disallowed characters.")
    return posixpath.normpath(cleaned)


def _verify_file_integrity(path: Path, expected_sha256: str, *, source: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise CheckpointIntegrityError(
            f"Checkpoint from {source} is missing or empty."
        )
    actual = compute_file_sha256(path)
    if not hmac.compare_digest(actual, expected_sha256):
        raise CheckpointIntegrityError(
            f"Checkpoint SHA-256 verification failed ({source}). "
            f"Expected {expected_sha256[:12]}..., got {actual[:12]}..."
        )


def _resolve_checkpoint_storage_client(
    *,
    storage_client: Optional[PrivateStorageBackend],
    storage_bucket: Optional[str],
    supabase_url: Optional[str],
    service_role_key: Optional[str],
    timeout_seconds: float,
) -> PrivateStorageBackend:
    if storage_client is not None:
        return storage_client

    bucket = (
        storage_bucket
        if storage_bucket is not None
        else (
            os.environ.get("RETINAGUARD_CHECKPOINT_STORAGE_BUCKET")
            or os.environ.get("SUPABASE_STORAGE_BUCKET")
            or DEFAULT_STORAGE_BUCKET
        )
    ).strip()
    url = (
        supabase_url
        if supabase_url is not None
        else os.environ.get("SUPABASE_URL", "")
    ).strip()
    key = (
        service_role_key
        if service_role_key is not None
        else os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    ).strip()

    if not bucket:
        raise CheckpointConfigurationError(
            "RETINAGUARD_CHECKPOINT_STORAGE_BUCKET (or SUPABASE_STORAGE_BUCKET) is required for remote checkpoint bootstrap."
        )
    if not url or not url.startswith(("https://", "http://")):
        raise CheckpointConfigurationError(
            "Valid SUPABASE_URL is required for remote checkpoint bootstrap."
        )
    if not key:
        raise CheckpointConfigurationError(
            "SUPABASE_SERVICE_ROLE_KEY is required for server-side private checkpoint bootstrap."
        )

    try:
        return SupabaseStorageBackend(
            supabase_url=url,
            service_role_key=key,
            bucket=bucket,
            timeout_seconds=timeout_seconds,
        )
    except StorageNotConfiguredError as exc:
        raise CheckpointConfigurationError(str(exc)) from exc


def ensure_verified_checkpoint(
    *,
    checkpoint_path: str | Path | None = None,
    expected_sha256: Optional[str] = None,
    storage_bucket: Optional[str] = None,
    storage_object: Optional[str] = None,
    supabase_url: Optional[str] = None,
    service_role_key: Optional[str] = None,
    storage_client: Optional[PrivateStorageBackend] = None,
    timeout_seconds: float = 60.0,
) -> Path:
    """Ensure the checkpoint exists at destination and matches expected SHA-256.

    Serializes concurrent startup calls per destination path so the checkpoint
    is downloaded at most once and atomically installed only after SHA-256
    verification succeeds.
    """
    raw_path = (
        str(checkpoint_path)
        if checkpoint_path is not None
        else os.environ.get("RETINAGUARD_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT_PATH))
    ).strip()
    dest = Path(raw_path) if raw_path else DEFAULT_CHECKPOINT_PATH
    expected_hash = resolve_expected_sha256(expected_sha256)

    with _get_path_lock(dest):
        if dest.is_file():
            _verify_file_integrity(dest, expected_hash, source="local disk")
            emit_json_log(
                logging.INFO,
                "checkpoint_verified_local",
                sha256_prefix=expected_hash[:12],
            )
            return dest

        raw_object = (
            storage_object
            if storage_object is not None
            else os.environ.get(
                "RETINAGUARD_CHECKPOINT_STORAGE_OBJECT",
                DEFAULT_CHECKPOINT_STORAGE_OBJECT,
            )
        ).strip()
        normalized_object = _validate_checkpoint_object_path(raw_object)

        client = _resolve_checkpoint_storage_client(
            storage_client=storage_client,
            storage_bucket=storage_bucket,
            supabase_url=supabase_url,
            service_role_key=service_role_key,
            timeout_seconds=timeout_seconds,
        )

        try:
            payload, _ = client.download_bytes(normalized_object)
        except StorageObjectNotFoundError as exc:
            raise CheckpointDownloadError(
                "Configured checkpoint object was not found in private storage."
            ) from exc
        except StorageError as exc:
            raise CheckpointDownloadError(
                "Failed to download checkpoint from private storage."
            ) from exc

        if not payload:
            raise CheckpointIntegrityError(
                "Downloaded checkpoint payload is empty or incomplete."
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest.parent,
                prefix=".ckpt_bootstrap_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            _verify_file_integrity(tmp_path, expected_hash, source="private storage download")
            os.replace(tmp_path, dest)
            tmp_path = None  # Ownership transferred atomically to dest
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        emit_json_log(
            logging.INFO,
            "checkpoint_bootstrapped_verified",
            sha256_prefix=expected_hash[:12],
        )
        return dest


def main() -> int:
    """CLI entrypoint for container startup scripts (``python -m backend.model_bootstrap``)."""
    try:
        ensure_verified_checkpoint()
        return 0
    except CheckpointBootstrapError as exc:
        emit_json_log(
            logging.ERROR,
            "checkpoint_bootstrap_failed",
            error_type=type(exc).__name__,
        )
        print(f"Checkpoint bootstrap failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
