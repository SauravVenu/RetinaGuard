"""Phase 9 Step C: Hospital-scoped private storage service (Supabase Storage + local dev backend).

Security invariants:
- Never creates public buckets or permanent public URLs.
- Production fails closed unless Supabase private storage is explicitly configured.
- Enforces strict relative path layout bound to hospital, patient, screening, and artifact kind:
  ``hospitals/{hospital_id}/patients/{patient_id}/screenings/{screening_id}/{artifact_filename}``
- Server-side service-role credentials only (never exposed to frontend or logged).
- Local development signed URLs use an HMAC-SHA256 key domain-separated from the JWT secret
  (``retinaguard-local-storage-v1``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import time
from typing import Optional
from urllib.parse import quote, unquote
import uuid

import httpx

logger = logging.getLogger("retinaguard.storage")

DEFAULT_STORAGE_BUCKET = "retinaguard-private"
DEFAULT_SIGNED_URL_TTL_SECONDS = 300
MIN_SIGNED_URL_TTL_SECONDS = 30
MAX_SIGNED_URL_TTL_SECONDS = 900
LOCAL_STORAGE_KEY_DOMAIN = b"retinaguard-local-storage-v1"

SAFE_ID_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAFE_STORAGE_PATH_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")

ORIGINAL_FILENAME_PATTERN = re.compile(r"^original\.(png|jpg|jpeg|webp|bmp|tiff)$")
GRADCAM_FILENAME_PATTERN = re.compile(r"^gradcam\.png$")
REPORT_FILENAME_PATTERN = re.compile(r"^(report\.pdf|report/[A-Za-z0-9_-]{8,64}\.pdf)$")

ALLOWED_IMAGE_EXTENSIONS: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/bmp": "bmp",
    "image/tiff": "tiff",
}


class StorageError(RuntimeError):
    """Base exception for private storage operations."""


class StoragePathError(StorageError):
    """Raised when an object path violates hospital/screening scoping or traversal rules."""


class StorageObjectNotFoundError(StorageError):
    """Raised when a requested private storage object does not exist."""


class StorageNotConfiguredError(StorageError):
    """Raised when Supabase storage is required but not properly configured."""


def derive_local_storage_signing_key(jwt_secret: str) -> bytes:
    """Derive a domain-separated HMAC-SHA256 key for local signed storage tokens."""
    if not jwt_secret:
        raise StorageNotConfiguredError("A non-empty signing secret is required.")
    return hmac.new(
        jwt_secret.encode("utf-8"),
        LOCAL_STORAGE_KEY_DOMAIN,
        hashlib.sha256,
    ).digest()


def get_signed_url_ttl_seconds(explicit: Optional[int] = None) -> int:
    if explicit is not None:
        return max(MIN_SIGNED_URL_TTL_SECONDS, min(int(explicit), MAX_SIGNED_URL_TTL_SECONDS))
    raw = os.environ.get("RETINAGUARD_SIGNED_URL_TTL_SECONDS", str(DEFAULT_SIGNED_URL_TTL_SECONDS)).strip()
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_SIGNED_URL_TTL_SECONDS
    return max(MIN_SIGNED_URL_TTL_SECONDS, min(val, MAX_SIGNED_URL_TTL_SECONDS))


def extension_for_content_type(content_type: Optional[str]) -> str:
    if not content_type:
        return "png"
    return ALLOWED_IMAGE_EXTENSIONS.get(content_type.strip().lower(), "png")


def build_screening_object_path(
    *,
    hospital_id: str,
    patient_id: str,
    screening_id: str,
    artifact_kind: str,
    extension: Optional[str] = None,
    version_id: Optional[str] = None,
) -> str:
    """Build a strict, hospital/patient/screening-scoped private storage path."""
    for name, val in (
        ("hospital_id", hospital_id),
        ("patient_id", patient_id),
        ("screening_id", screening_id),
    ):
        if not val or not SAFE_ID_SEGMENT_PATTERN.match(val):
            raise StoragePathError(f"Invalid {name} segment for private storage path.")

    if artifact_kind == "original":
        ext = (extension or "png").strip().lower().lstrip(".")
        if ext not in {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}:
            ext = "png"
        rel_artifact = f"original.{ext}"
    elif artifact_kind == "gradcam":
        rel_artifact = "gradcam.png"
    elif artifact_kind == "report":
        ver = (version_id or uuid.uuid4().hex).strip()
        if not re.match(r"^[A-Za-z0-9_-]{8,64}$", ver):
            raise StoragePathError("Invalid report version identifier.")
        rel_artifact = f"report/{ver}.pdf"
    else:
        raise StoragePathError(f"Unsupported artifact kind '{artifact_kind}'.")

    path = f"hospitals/{hospital_id}/patients/{patient_id}/screenings/{screening_id}/{rel_artifact}"
    return validate_screening_artifact_path(
        path,
        expected_hospital_id=hospital_id,
        expected_patient_id=patient_id,
        expected_screening_id=screening_id,
        artifact_kind=artifact_kind,
    )


def validate_hospital_object_path(path: str, *, expected_hospital_id: str) -> str:
    """Validate and normalize a private storage path strictly under hospitals/{expected_hospital_id}/."""
    if not path or not path.strip():
        raise StoragePathError("Storage object path must not be empty.")
    cleaned = path.strip()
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
            raise StoragePathError("Invalid private storage path format.")
        segments = candidate.split("/")
        if any(seg in ("", ".", "..") for seg in segments):
            raise StoragePathError("Path traversal segments are prohibited.")

    if not SAFE_STORAGE_PATH_PATTERN.match(cleaned):
        raise StoragePathError("Storage path contains disallowed characters.")

    normalized = posixpath.normpath(cleaned)
    expected_prefix = f"hospitals/{expected_hospital_id}/"
    if not normalized.startswith(expected_prefix) or len(normalized) <= len(expected_prefix):
        raise StoragePathError("Storage path escapes the authenticated hospital namespace.")
    return normalized


def validate_screening_artifact_path(
    object_path: str,
    *,
    expected_hospital_id: str,
    expected_patient_id: str,
    expected_screening_id: str,
    artifact_kind: str,
) -> str:
    """Enforce exact ownership binding to hospital, patient, screening, and artifact kind."""
    normalized = validate_hospital_object_path(
        object_path, expected_hospital_id=expected_hospital_id
    )
    expected_prefix = (
        f"hospitals/{expected_hospital_id}/patients/{expected_patient_id}"
        f"/screenings/{expected_screening_id}/"
    )
    if not normalized.startswith(expected_prefix):
        raise StoragePathError(
            "Storage path does not match the authorized hospital, patient, and screening."
        )

    suffix = normalized[len(expected_prefix) :]
    if artifact_kind == "original":
        pattern = ORIGINAL_FILENAME_PATTERN
    elif artifact_kind == "gradcam":
        pattern = GRADCAM_FILENAME_PATTERN
    elif artifact_kind == "report":
        pattern = REPORT_FILENAME_PATTERN
    else:
        raise StoragePathError(f"Unsupported artifact kind '{artifact_kind}'.")

    if not pattern.match(suffix):
        raise StoragePathError(
            f"Storage path filename does not match expected '{artifact_kind}' artifact format."
        )
    return normalized


class PrivateStorageBackend(ABC):
    """Abstract interface for private hospital-scoped object storage."""

    backend_name: str

    @abstractmethod
    def upload_bytes(self, object_path: str, data: bytes, content_type: str) -> str:
        """Upload raw bytes to private storage and return the normalized object path."""

    @abstractmethod
    def download_bytes(self, object_path: str) -> tuple[bytes, str]:
        """Download raw bytes and content type; raise StorageObjectNotFoundError if missing."""

    @abstractmethod
    def delete_object(self, object_path: str) -> None:
        """Delete an object (best-effort idempotent cleanup for failed transactions)."""

    @abstractmethod
    def create_signed_url(
        self,
        object_path: str,
        *,
        expires_in_seconds: int = DEFAULT_SIGNED_URL_TTL_SECONDS,
        base_url: Optional[str] = None,
    ) -> tuple[str, int]:
        """Create a short-lived signed download URL and return (signed_url, expires_in_seconds)."""

    def cleanup_uploaded_objects(self, object_paths: list[str]) -> None:
        """Best-effort cleanup of uploaded objects; logs sanitized warning on failure."""
        for path in reversed(object_paths):
            try:
                self.delete_object(path)
            except Exception as exc:
                logger.warning(
                    "Best-effort private storage cleanup failed (%s).",
                    type(exc).__name__,
                )


class SupabaseStorageBackend(PrivateStorageBackend):
    """Server-side Supabase Storage REST v1 client for private buckets."""

    backend_name = "supabase"

    def __init__(
        self,
        *,
        supabase_url: str,
        service_role_key: str,
        bucket: str = DEFAULT_STORAGE_BUCKET,
        timeout_seconds: float = 20.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        cleaned_url = supabase_url.strip().rstrip("/")
        cleaned_key = service_role_key.strip()
        cleaned_bucket = bucket.strip()
        if (
            not cleaned_url
            or not cleaned_url.startswith(("https://", "http://"))
            or not cleaned_key
            or not cleaned_bucket
        ):
            raise StorageNotConfiguredError(
                "Valid SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, and SUPABASE_STORAGE_BUCKET are required."
            )
        self.supabase_url = cleaned_url
        self._service_role_key = cleaned_key
        self.bucket = cleaned_bucket
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._service_role_key}",
            "apikey": self._service_role_key,
        }
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        try:
            if self._http_client is not None:
                return self._http_client.request(method, url, **kwargs)
            with httpx.Client(timeout=self.timeout_seconds) as client:
                return client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            logger.warning("Supabase storage request timed out (%s).", method)
            raise StorageError("Private storage request timed out.") from exc
        except httpx.ConnectError as exc:
            logger.warning("Supabase storage connection failed (%s).", method)
            raise StorageError("Unable to connect to private storage service.") from exc
        except httpx.HTTPError as exc:
            logger.warning("Supabase storage transport error (%s: %s).", method, type(exc).__name__)
            raise StorageError("Private storage transport error occurred.") from exc

    def upload_bytes(self, object_path: str, data: bytes, content_type: str) -> str:
        encoded_path = quote(object_path, safe="/")
        url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{encoded_path}"
        resp = self._request(
            "POST",
            url,
            headers=self._headers(
                {
                    "Content-Type": content_type,
                    "x-upsert": "true",
                }
            ),
            content=data,
        )
        if resp.status_code >= 400:
            raise StorageError(f"Supabase private upload failed with HTTP {resp.status_code}.")
        return object_path

    def download_bytes(self, object_path: str) -> tuple[bytes, str]:
        encoded_path = quote(object_path, safe="/")
        url = f"{self.supabase_url}/storage/v1/object/authenticated/{self.bucket}/{encoded_path}"
        resp = self._request("GET", url, headers=self._headers())
        if resp.status_code in (400, 404):
            raise StorageObjectNotFoundError("Requested storage object was not found.")
        if resp.status_code >= 400:
            raise StorageError(f"Supabase private download failed with HTTP {resp.status_code}.")
        content_type = resp.headers.get("content-type", "application/octet-stream")
        return resp.content, content_type

    def delete_object(self, object_path: str) -> None:
        url = f"{self.supabase_url}/storage/v1/object/{self.bucket}"
        resp = self._request(
            "DELETE",
            url,
            headers=self._headers({"Content-Type": "application/json"}),
            json={"prefixes": [object_path]},
        )
        if resp.status_code >= 400 and resp.status_code != 404:
            raise StorageError(f"Supabase object deletion failed with HTTP {resp.status_code}.")

    def create_signed_url(
        self,
        object_path: str,
        *,
        expires_in_seconds: int = DEFAULT_SIGNED_URL_TTL_SECONDS,
        base_url: Optional[str] = None,
    ) -> tuple[str, int]:
        ttl = get_signed_url_ttl_seconds(expires_in_seconds)
        encoded_path = quote(object_path, safe="/")
        url = f"{self.supabase_url}/storage/v1/object/sign/{self.bucket}/{encoded_path}"
        resp = self._request(
            "POST",
            url,
            headers=self._headers({"Content-Type": "application/json"}),
            json={"expiresIn": ttl},
        )
        if resp.status_code in (400, 404):
            raise StorageObjectNotFoundError("Requested storage object was not found.")
        if resp.status_code >= 400:
            raise StorageError(f"Supabase signed URL creation failed with HTTP {resp.status_code}.")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise StorageError("Supabase storage returned a non-JSON signed URL response.") from exc
        if not isinstance(payload, dict):
            raise StorageError("Supabase storage returned an unexpected signed URL payload.")
        signed_part = payload.get("signedURL") or payload.get("signedUrl")
        if not isinstance(signed_part, str) or not signed_part.strip():
            raise StorageError("Supabase storage did not return a signed URL.")
        if signed_part.startswith(("http://", "https://")):
            return signed_part, ttl
        prefix = "/storage/v1" if not signed_part.startswith("/storage/v1") else ""
        return f"{self.supabase_url}{prefix}{signed_part}", ttl


class LocalPrivateStorageBackend(PrivateStorageBackend):
    """Gitignored local private storage backend for development and automated tests.

    Issues HMAC-SHA256 short-lived signed tokens using a domain-separated key derived
    from the application secret (``retinaguard-local-storage-v1``).
    """

    backend_name = "local"

    def __init__(self, *, root_dir: Path, signing_secret: str) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._signing_key = derive_local_storage_signing_key(signing_secret)

    def _resolve_safe_file(self, object_path: str) -> Path:
        parts = object_path.split("/")
        if len(parts) < 3 or parts[0] != "hospitals":
            raise StoragePathError("Object path must reside under hospitals/{hospital_id}/.")
        normalized = validate_hospital_object_path(object_path, expected_hospital_id=parts[1])
        target = (self.root_dir / normalized).resolve()
        try:
            target.relative_to(self.root_dir)
        except ValueError as exc:
            raise StoragePathError("Resolved storage path escapes root directory.") from exc
        return target

    @staticmethod
    def _guess_content_type(path: str) -> str:
        lower = path.lower()
        if lower.endswith(".pdf"):
            return "application/pdf"
        if lower.endswith(".png"):
            return "image/png"
        if lower.endswith((".jpg", ".jpeg")):
            return "image/jpeg"
        if lower.endswith(".webp"):
            return "image/webp"
        if lower.endswith(".bmp"):
            return "image/bmp"
        if lower.endswith(".tiff"):
            return "image/tiff"
        return "application/octet-stream"

    @staticmethod
    def _fs_path(path: Path) -> Path:
        if os.name == "nt":
            raw = str(path)
            if not raw.startswith("\\\\?\\") and len(raw) >= 240:
                return Path("\\\\?\\" + raw)
        return path

    def upload_bytes(self, object_path: str, data: bytes, content_type: str) -> str:
        target = self._fs_path(self._resolve_safe_file(object_path))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return object_path

    def download_bytes(self, object_path: str) -> tuple[bytes, str]:
        target = self._fs_path(self._resolve_safe_file(object_path))
        if not target.is_file():
            raise StorageObjectNotFoundError("Requested storage object was not found.")
        return target.read_bytes(), self._guess_content_type(object_path)

    def delete_object(self, object_path: str) -> None:
        target = self._fs_path(self._resolve_safe_file(object_path))
        if target.is_file():
            target.unlink()

    def create_signed_token(
        self,
        object_path: str,
        *,
        expires_in_seconds: int = DEFAULT_SIGNED_URL_TTL_SECONDS,
    ) -> tuple[str, int]:
        ttl = get_signed_url_ttl_seconds(expires_in_seconds)
        target = self._fs_path(self._resolve_safe_file(object_path))
        if not target.is_file():
            raise StorageObjectNotFoundError("Requested storage object was not found.")
        payload = {"p": object_path, "exp": int(time.time()) + ttl}
        raw_payload = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        encoded_payload = base64.urlsafe_b64encode(raw_payload).decode("ascii").rstrip("=")
        sig = hmac.new(
            self._signing_key, encoded_payload.encode("ascii"), hashlib.sha256
        ).hexdigest()
        return f"{encoded_payload}.{sig}", ttl

    def verify_signed_token(self, token: str) -> str:
        """Verify HMAC signature and expiry of a local signed token; returns object_path."""
        if not token or "." not in token:
            raise StoragePathError("Invalid signed storage token.")
        encoded_payload, provided_sig = token.rsplit(".", 1)
        expected_sig = hmac.new(
            self._signing_key, encoded_payload.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(provided_sig, expected_sig):
            raise StoragePathError("Invalid signed storage token signature.")
        padding = "=" * (-len(encoded_payload) % 4)
        try:
            decoded = json.loads(base64.urlsafe_b64decode(encoded_payload + padding).decode("utf-8"))
        except Exception as exc:
            raise StoragePathError("Malformed signed storage token.") from exc
        exp = decoded.get("exp")
        object_path = decoded.get("p")
        if not isinstance(exp, int) or int(time.time()) > exp:
            raise StoragePathError("Signed storage URL has expired.")
        if not isinstance(object_path, str):
            raise StoragePathError("Invalid storage token payload.")
        self._resolve_safe_file(object_path)
        return object_path

    def create_signed_url(
        self,
        object_path: str,
        *,
        expires_in_seconds: int = DEFAULT_SIGNED_URL_TTL_SECONDS,
        base_url: Optional[str] = None,
    ) -> tuple[str, int]:
        token, ttl = self.create_signed_token(object_path, expires_in_seconds=expires_in_seconds)
        prefix = (base_url or "").rstrip("/")
        return f"{prefix}/storage/signed?token={quote(token, safe='')}", ttl


def create_storage_backend(
    *,
    env: str,
    signing_secret: str,
    local_root_dir: Optional[Path] = None,
) -> PrivateStorageBackend:
    """Resolve the active private storage backend; fails closed in production."""
    explicit_backend = os.environ.get("RETINAGUARD_STORAGE_BACKEND", "").strip().lower()
    supabase_url = os.environ.get("SUPABASE_URL", "").strip()
    service_role_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    bucket = (
        os.environ.get("SUPABASE_STORAGE_BUCKET", DEFAULT_STORAGE_BUCKET).strip()
        or DEFAULT_STORAGE_BUCKET
    )

    if env == "production":
        if explicit_backend == "local":
            raise StorageNotConfiguredError(
                "RETINAGUARD_STORAGE_BACKEND=local is prohibited in production. "
                "Configure Supabase private storage."
            )
        if explicit_backend not in ("", "supabase"):
            raise StorageNotConfiguredError(
                f"Invalid RETINAGUARD_STORAGE_BACKEND='{explicit_backend}' for production."
            )
        if not supabase_url or not supabase_url.startswith("https://") or not service_role_key:
            raise StorageNotConfiguredError(
                "Supabase private storage credentials (HTTPS SUPABASE_URL and "
                "SUPABASE_SERVICE_ROLE_KEY) are required in production."
            )
        return SupabaseStorageBackend(
            supabase_url=supabase_url,
            service_role_key=service_role_key,
            bucket=bucket,
        )

    if explicit_backend == "supabase" or (
        not explicit_backend and supabase_url and service_role_key
    ):
        return SupabaseStorageBackend(
            supabase_url=supabase_url,
            service_role_key=service_role_key,
            bucket=bucket,
        )

    if explicit_backend not in ("", "local"):
        raise StorageNotConfiguredError(
            f"Invalid RETINAGUARD_STORAGE_BACKEND='{explicit_backend}'. Expected 'supabase' or 'local'."
        )

    root = local_root_dir or Path(
        os.environ.get("RETINAGUARD_LOCAL_STORAGE_DIR", "artifacts/private_storage")
    )
    return LocalPrivateStorageBackend(root_dir=root, signing_secret=signing_secret)
