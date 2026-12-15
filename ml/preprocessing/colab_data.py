"""Reusable Colab-friendly APTOS 2019 dataset discovery and Kaggle recovery helper.

Ensures notebooks can run end-to-end with a single "Run all" click in Google Colab:
1. Checks whether the APTOS 2019 ZIP archive or extracted folder already exists.
2. Reuses any valid existing archive/folder without re-downloading.
3. If missing, authenticates via the ``KAGGLE_API_TOKEN`` secret stored in Google
   Colab Secrets (or environment variable) and downloads the competition archive
   into a local runtime directory outside the Git repository.
4. Handles missing secrets, HTTP 401 auth errors, and HTTP 403 competition-rules
   errors cleanly while NEVER printing or exposing token values.
5. Extracts the archive ONLY when explicitly requested AND not already extracted.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

APTOS_COMPETITION_SLUG = "aptos2019-blindness-detection"
DEFAULT_DOWNLOAD_DIR = Path("/content/data/aptos2019")
DEFAULT_ARCHIVE_NAME = f"{APTOS_COMPETITION_SLUG}.zip"

DEFAULT_CANDIDATE_PATHS: tuple[Path, ...] = (
    DEFAULT_DOWNLOAD_DIR / DEFAULT_ARCHIVE_NAME,
    Path("/content") / DEFAULT_ARCHIVE_NAME,
    DEFAULT_DOWNLOAD_DIR,
    Path("/content/aptos2019"),
    Path("/content/drive/MyDrive/aptos2019-blindness-detection.zip"),
    Path("/content/drive/MyDrive/RetinaGuard/aptos2019-blindness-detection.zip"),
    Path("/content/drive/MyDrive/datasets/aptos2019-blindness-detection.zip"),
    Path("/content/drive/MyDrive/aptos2019"),
    Path("/content/drive/MyDrive/datasets/aptos2019"),
)


def _scrub_secret(text: str, secret: str | None) -> str:
    """Remove any accidental occurrence of a secret token before displaying errors."""
    if not text or not secret:
        return text
    cleaned = text.replace(secret, "[REDACTED]")
    # Also redact parsed JSON key values if the token was stored as a kaggle.json blob.
    try:
        parsed = json.loads(secret)
        if isinstance(parsed, dict):
            for val in parsed.values():
                if isinstance(val, str) and len(val) >= 6:
                    cleaned = cleaned.replace(val, "[REDACTED]")
    except (ValueError, TypeError):
        pass
    if ":" in secret:
        for part in secret.split(":", 1):
            if len(part) >= 6:
                cleaned = cleaned.replace(part, "[REDACTED]")
    return cleaned


def is_valid_aptos_source(path: Path) -> bool:
    """Return True if ``path`` is a valid APTOS ZIP archive or extracted directory."""
    if not path.exists():
        return False
    if path.is_file():
        return path.suffix.lower() == ".zip" and path.stat().st_size > 0 and zipfile.is_zipfile(path)
    if path.is_dir():
        # Valid extracted directory contains train.csv at root or one level deep.
        if (path / "train.csv").is_file():
            return True
        for child in path.iterdir():
            if child.is_dir() and (child / "train.csv").is_file():
                return True
    return False


def find_existing_aptos_source(
    explicit_path: str | Path | None = None,
    candidate_paths: Sequence[str | Path] | None = None,
) -> Path | None:
    """Locate an existing valid APTOS ZIP archive or extracted folder without downloading."""
    search_list: list[Path] = []
    if explicit_path is not None and str(explicit_path).strip():
        search_list.append(Path(explicit_path))
    candidates = candidate_paths if candidate_paths is not None else DEFAULT_CANDIDATE_PATHS
    for item in candidates:
        p = Path(item)
        if p not in search_list:
            search_list.append(p)

    for candidate in search_list:
        if is_valid_aptos_source(candidate):
            return candidate

    # Dynamic scan under /content (depth <= 2) when using default candidates so non-standard
    # runtime locations are detected without assuming a single fixed path.
    if candidate_paths is None:
        colab_root = Path("/content")
        skip_names = {"sample_data", "RetinaGuard", ".config"}
        if colab_root.is_dir():
            for child in sorted(colab_root.iterdir()):
                if child.name in skip_names or child in search_list:
                    continue
                if child.is_file() and "aptos" in child.name.lower() and is_valid_aptos_source(child):
                    return child
                if child.is_dir():
                    if is_valid_aptos_source(child):
                        return child
                    try:
                        for grand in sorted(child.iterdir()):
                            if grand.is_file() and "aptos" in grand.name.lower() and is_valid_aptos_source(grand):
                                return grand
                            if grand.is_dir() and is_valid_aptos_source(grand):
                                return grand
                    except PermissionError:
                        continue
    return None


def _read_kaggle_secret(secret_name: str = "KAGGLE_API_TOKEN") -> str:
    """Fetch Kaggle API token from Colab Secrets or environment without printing it."""
    token: str | None = None
    colab_error: str | None = None

    try:
        from google.colab import userdata  # type: ignore

        try:
            token = userdata.get(secret_name)
        except Exception as exc:  # SecretNotFoundError / NotebookAccessError
            colab_error = type(exc).__name__
    except ImportError:
        pass

    if not token:
        token = os.environ.get(secret_name)

    if token is None or not str(token).strip():
        hint = (
            f" (Colab Secrets error: {colab_error})"
            if colab_error
            else ""
        )
        raise RuntimeError(
            f"Kaggle API token '{secret_name}' was not found{hint}. "
            "In Google Colab, open the left sidebar Key icon (Secrets), add "
            f"'{secret_name}', and toggle Notebook Access ON for this notebook."
        )
    return str(token).strip()


def build_kaggle_env(
    token: str,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a subprocess environment for the Kaggle CLI without writing secrets into Git.

    Supports three token formats transparently:
    1. Modern Kaggle API token string (e.g., ``KGAT_...``) -> ``KAGGLE_API_TOKEN``.
    2. Full ``kaggle.json`` JSON payload ``{"username": "...", "key": "..."}`` ->
       ``KAGGLE_USERNAME`` and ``KAGGLE_KEY``.
    3. ``username:key`` string -> ``KAGGLE_USERNAME`` and ``KAGGLE_KEY``.
    """
    env = dict(base_env if base_env is not None else os.environ)
    stripped = token.strip()

    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "KAGGLE_API_TOKEN looks like JSON but could not be parsed. "
                "Store either a raw Kaggle API token or valid kaggle.json content."
            ) from exc
        username = str(parsed.get("username", "")).strip()
        key = str(parsed.get("key", "")).strip()
        if not username or not key:
            raise RuntimeError(
                "JSON KAGGLE_API_TOKEN must contain non-empty 'username' and 'key' fields."
            )
        env["KAGGLE_USERNAME"] = username
        env["KAGGLE_KEY"] = key
        env.pop("KAGGLE_API_TOKEN", None)
        return env

    if ":" in stripped and not stripped.startswith("KGAT_"):
        username, key = stripped.split(":", 1)
        username, key = username.strip(), key.strip()
        if username and key:
            env["KAGGLE_USERNAME"] = username
            env["KAGGLE_KEY"] = key
            env.pop("KAGGLE_API_TOKEN", None)
            return env

    # Default: modern Kaggle API token format (KGAT_...) supported by kaggle>=1.7.
    env["KAGGLE_API_TOKEN"] = stripped
    return env


def ensure_packages_installed(
    import_to_pip: dict[str, str],
    installer: Callable[[list[str]], None] | None = None,
) -> list[str]:
    """Install only packages that are missing in the current Python environment."""
    import importlib.util

    missing_pip: list[str] = []
    for import_name, pip_spec in import_to_pip.items():
        if importlib.util.find_spec(import_name) is None:
            missing_pip.append(pip_spec)

    if not missing_pip:
        return []

    if installer is not None:
        installer(missing_pip)
    else:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing_pip],
            check=True,
        )
    return missing_pip


def download_aptos_from_kaggle(
    download_dir: str | Path = DEFAULT_DOWNLOAD_DIR,
    secret_name: str = "KAGGLE_API_TOKEN",
    competition: str = APTOS_COMPETITION_SLUG,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> Path:
    """Download the APTOS 2019 ZIP archive using Kaggle CLI + Colab Secret token.

    Never prints or logs the secret token. Cleans up invalid/partial downloads on error.
    """
    target_dir = Path(download_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / f"{competition}.zip"

    if is_valid_aptos_source(archive_path):
        return archive_path

    token = _read_kaggle_secret(secret_name=secret_name)
    env = build_kaggle_env(token)

    # Install Kaggle CLI only if missing (or upgrade only if KGAT_ token requires kaggle>=1.7).
    if runner is None:
        needs_kaggle_install = shutil.which("kaggle") is None
        if not needs_kaggle_install and token.startswith("KGAT_"):
            try:
                from importlib.metadata import version as _pkg_version

                parts = tuple(int(p) for p in _pkg_version("kaggle").split(".")[:2])
                if parts < (1, 7):
                    needs_kaggle_install = True
            except Exception:
                needs_kaggle_install = True
        if needs_kaggle_install:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "kaggle"],
                check=True,
            )

    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        candidate_bin = Path(sys.executable).parent / "kaggle"
        if candidate_bin.exists():
            kaggle_bin = str(candidate_bin)

    if kaggle_bin is not None:
        cmd = [
            kaggle_bin,
            "competitions",
            "download",
            "-c",
            competition,
            "-p",
            str(target_dir),
        ]
    else:
        cmd = [
            sys.executable,
            "-c",
            "import sys; from kaggle.cli import main; sys.argv = sys.argv[1:]; main()",
            "kaggle",
            "competitions",
            "download",
            "-c",
            competition,
            "-p",
            str(target_dir),
        ]
    exec_fn = runner or subprocess.run
    proc = exec_fn(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode != 0:
        combined = _scrub_secret(f"{proc.stdout or ''}\n{proc.stderr or ''}".strip(), token)
        lower = combined.lower()
        if "401" in lower or "unauthorized" in lower or "could not authenticate" in lower:
            raise RuntimeError(
                "Kaggle authentication failed (401 Unauthorized). "
                "Verify that your KAGGLE_API_TOKEN in Colab Secrets is valid and not expired."
            )
        if "403" in lower or "forbidden" in lower or "rules" in lower or "accept" in lower:
            raise RuntimeError(
                f"Kaggle denied access to '{competition}' (403 Forbidden). "
                f"Please accept the competition rules once at "
                f"https://www.kaggle.com/competitions/{competition}/rules "
                "using the Kaggle account associated with KAGGLE_API_TOKEN, then re-run."
            )
        raise RuntimeError(
            f"Kaggle download failed for '{competition}' (exit code {proc.returncode}). "
            f"Details: {combined[:500]}"
        )

    if not is_valid_aptos_source(archive_path):
        # Fallback: look for any valid .zip created in target_dir.
        zips = sorted(p for p in target_dir.glob("*.zip") if is_valid_aptos_source(p))
        if zips:
            return zips[0]
        if archive_path.exists():
            archive_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Kaggle command finished, but no valid ZIP archive was found in {target_dir}."
        )
    return archive_path


def extract_archive_if_needed(
    archive_path: str | Path,
    extract_dir: str | Path | None = None,
) -> Path:
    """Extract an APTOS ZIP archive ONLY if ``train.csv`` is not already extracted."""
    zip_path = Path(archive_path)
    if not is_valid_aptos_source(zip_path) or not zip_path.is_file():
        raise FileNotFoundError(f"Expected a valid ZIP archive to extract, got: {zip_path}")

    target_dir = Path(extract_dir) if extract_dir is not None else zip_path.parent / "extracted"
    if is_valid_aptos_source(target_dir):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Guard against Zip Slip path traversal before extracting.
        target_resolved = target_dir.resolve()
        for member in zf.infolist():
            dest = (target_dir / member.filename).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Unsafe archive entry path detected: {member.filename}")
        zf.extractall(target_dir)
    return target_dir


def resolve_or_download_aptos(
    explicit_path: str | Path | None = None,
    download_dir: str | Path = DEFAULT_DOWNLOAD_DIR,
    candidate_paths: Sequence[str | Path] | None = None,
    secret_name: str = "KAGGLE_API_TOKEN",
    extract_if_needed: bool = False,
    extract_dir: str | Path | None = None,
    allow_kaggle_download: bool = True,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> Path:
    """Resolve an existing APTOS ZIP/folder, or recover it via Kaggle Secret if missing.

    Args:
        explicit_path: Optional user-provided ZIP or directory path.
        download_dir: Local Colab runtime directory outside the Git repo where
            the ZIP archive is stored when downloaded.
        candidate_paths: Ordered paths checked before triggering a download.
        secret_name: Colab Secret / env var name holding the Kaggle API token.
        extract_if_needed: If False (default), returns the existing/downloaded ZIP
            directly since ``aptos_audit.py`` and ``splits.py`` stream from ZIPs
            without extracting GBs of PNGs. If True, extracts once into
            ``extract_dir`` when given a ZIP.
        extract_dir: Optional destination directory when ``extract_if_needed=True``.
        allow_kaggle_download: Set False to prevent network downloads (useful in offline checks).
        runner: Optional subprocess runner override for unit testing.

    Returns:
        Path to the ready-to-use APTOS ZIP archive or extracted directory.
    """
    existing = find_existing_aptos_source(
        explicit_path=explicit_path,
        candidate_paths=candidate_paths,
    )
    if existing is not None:
        source = existing
    else:
        if not allow_kaggle_download:
            raise FileNotFoundError(
                "APTOS dataset was not found locally and automatic Kaggle download is disabled."
            )
        source = download_aptos_from_kaggle(
            download_dir=download_dir,
            secret_name=secret_name,
            runner=runner,
        )

    if extract_if_needed and source.is_file() and source.suffix.lower() == ".zip":
        return extract_archive_if_needed(source, extract_dir=extract_dir)
    return source
