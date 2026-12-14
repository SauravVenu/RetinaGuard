"""Local unit tests for Colab APTOS dataset recovery and notebook invariants.

Verifies zero-download reuse of existing archives/folders, mocked Kaggle recovery
via KAGGLE_API_TOKEN (in KGAT, JSON, and username:key formats), secret redaction,
401/403 actionable errors, optional extraction, and Notebook 01 & 02 structure.
"""

from __future__ import annotations

import ast
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from ml.preprocessing.colab_data import (
    APTOS_COMPETITION_SLUG,
    build_kaggle_env,
    download_aptos_from_kaggle,
    ensure_packages_installed,
    extract_archive_if_needed,
    find_existing_aptos_source,
    resolve_or_download_aptos,
)


def _create_dummy_aptos_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("train.csv", "id_code,diagnosis\nsample_1,0\n")
        zf.writestr("test.csv", "id_code\ntest_1\n")


def test_reuses_existing_zip_without_downloading(tmp_path: Path) -> None:
    existing_zip = tmp_path / f"{APTOS_COMPETITION_SLUG}.zip"
    _create_dummy_aptos_zip(existing_zip)

    called = {"count": 0}

    def _forbid_download(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("Downloader must not be called when archive already exists")

    resolved = resolve_or_download_aptos(
        explicit_path=None,
        download_dir=tmp_path / "dl",
        candidate_paths=[existing_zip],
        extract_if_needed=False,
        runner=_forbid_download,
    )
    assert resolved == existing_zip
    assert called["count"] == 0


def test_reuses_existing_extracted_directory_without_downloading(tmp_path: Path) -> None:
    extracted = tmp_path / "aptos_dir"
    extracted.mkdir()
    (extracted / "train.csv").write_text("id_code,diagnosis\na,0\n", encoding="utf-8")

    found = find_existing_aptos_source(candidate_paths=[extracted])
    assert found == extracted

    resolved = resolve_or_download_aptos(
        candidate_paths=[extracted],
        allow_kaggle_download=False,
    )
    assert resolved == extracted


def test_build_kaggle_env_supports_all_token_formats() -> None:
    # 1. Modern KGAT token
    env_kgat = build_kaggle_env("KGAT_fake_secret_token_12345", base_env={})
    assert env_kgat["KAGGLE_API_TOKEN"] == "KGAT_fake_secret_token_12345"
    assert "KAGGLE_USERNAME" not in env_kgat

    # 2. kaggle.json JSON blob
    env_json = build_kaggle_env('{"username": "alice", "key": "secretkey99"}', base_env={})
    assert env_json["KAGGLE_USERNAME"] == "alice"
    assert env_json["KAGGLE_KEY"] == "secretkey99"
    assert "KAGGLE_API_TOKEN" not in env_json

    # 3. username:key string
    env_colon = build_kaggle_env("bob:secretkey88", base_env={})
    assert env_colon["KAGGLE_USERNAME"] == "bob"
    assert env_colon["KAGGLE_KEY"] == "secretkey88"


def test_missing_kaggle_secret_raises_clear_colab_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="KAGGLE_API_TOKEN"):
        download_aptos_from_kaggle(download_dir=tmp_path / "dl", runner=lambda *a, **kw: None)


def test_downloads_when_missing_and_extracts_only_if_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret_val = "KGAT_super_secret_do_not_expose_987654"
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret_val)
    dl_dir = tmp_path / "runtime_data"
    calls: list[dict] = []

    def _fake_runner(cmd, env=None, **kwargs):
        calls.append({"cmd": cmd, "has_token": env.get("KAGGLE_API_TOKEN") == secret_val})
        _create_dummy_aptos_zip(dl_dir / f"{APTOS_COMPETITION_SLUG}.zip")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="Downloaded", stderr="")

    # First call: missing -> downloads ZIP, does not extract when extract_if_needed=False.
    zip_path = resolve_or_download_aptos(
        download_dir=dl_dir,
        candidate_paths=[dl_dir / f"{APTOS_COMPETITION_SLUG}.zip"],
        extract_if_needed=False,
        runner=_fake_runner,
    )
    assert zip_path.is_file() and zip_path.suffix == ".zip"
    assert len(calls) == 1 and calls[0]["has_token"] is True

    # Second call with extract_if_needed=True: reuses ZIP (no re-download!) and extracts once.
    extracted_dir = resolve_or_download_aptos(
        download_dir=dl_dir,
        candidate_paths=[zip_path],
        extract_if_needed=True,
        extract_dir=dl_dir / "extracted",
        runner=_fake_runner,
    )
    assert len(calls) == 1  # Still only 1 download
    assert extracted_dir.is_dir()
    assert (extracted_dir / "train.csv").is_file()

    # Third call to extract_archive_if_needed skips re-extraction cleanly.
    again = extract_archive_if_needed(zip_path, extract_dir=dl_dir / "extracted")
    assert again == extracted_dir


def test_kaggle_errors_are_actionable_and_never_expose_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret_val = "KGAT_ultra_secret_token_xyz987"
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret_val)

    def _fail_401(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr=f"401 Unauthorized for token {secret_val}"
        )

    with pytest.raises(RuntimeError, match="401 Unauthorized") as exc_401:
        download_aptos_from_kaggle(download_dir=tmp_path / "e401", runner=_fail_401)
    assert secret_val not in str(exc_401.value)

    def _fail_403(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr=f"403 Forbidden: must accept rules ({secret_val})"
        )

    with pytest.raises(RuntimeError, match="accept the competition rules") as exc_403:
        download_aptos_from_kaggle(download_dir=tmp_path / "e403", runner=_fail_403)
    assert secret_val not in str(exc_403.value)

    def _fail_generic(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=2, stdout="", stderr=f"Unexpected error leaking {secret_val}"
        )

    with pytest.raises(RuntimeError, match="REDACTED") as exc_gen:
        download_aptos_from_kaggle(download_dir=tmp_path / "egen", runner=_fail_generic)
    assert secret_val not in str(exc_gen.value)


def test_ensure_packages_installed_only_installs_missing() -> None:
    installed_batches: list[list[str]] = []
    missing = ensure_packages_installed(
        {"numpy": "numpy", "nonexistent_fake_pkg_xyz": "fake-pkg-xyz"},
        installer=lambda pkgs: installed_batches.append(pkgs),
    )
    assert missing == ["fake-pkg-xyz"]
    assert installed_batches == [["fake-pkg-xyz"]]


@pytest.mark.parametrize(
    "notebook_path",
    [
        Path("notebooks/01_aptos_dataset_audit.ipynb"),
        Path("notebooks/02_aptos_splits_and_preprocessing.ipynb"),
    ],
)
def test_colab_notebooks_support_one_click_recovery_and_disable_drive_by_default(
    notebook_path: Path,
) -> None:
    assert notebook_path.exists()
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    combined = "\n".join("".join(c["source"]) for c in code_cells)

    assert "MOUNT_GOOGLE_DRIVE = False" in combined
    assert "resolve_or_download_aptos" in combined
    assert "KAGGLE_API_TOKEN" in combined
    assert "ensure_packages_installed" in combined
    assert "EXTRACT_ARCHIVE_IF_NEEDED = False" in combined

    for idx, cell in enumerate(code_cells):
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in {notebook_path} cell {idx}: {exc}")
