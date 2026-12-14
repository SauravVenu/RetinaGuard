"""Automated tests for Phase 1 artifact validator, visual panel export, and Colab backend safety."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ml.preprocessing.phase1_closure import (
    export_missing_phase1_bundle,
    validate_phase1_artifacts,
)


def _make_synth_fundus(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((220, 260, 3), dtype=np.uint8)
    cv2.circle(img, (130, 110), 82, (150, 95, 55), thickness=-1)
    ox = 130 + int(rng.integers(-30, 30))
    oy = 110 + int(rng.integers(-25, 25))
    cv2.circle(img, (ox, oy), 12, (235, 210, 145), thickness=-1)
    for _ in range(6):
        x2 = int(rng.integers(70, 190))
        y2 = int(rng.integers(50, 170))
        cv2.line(img, (ox, oy), (x2, y2), (70, 20, 15), 2)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _create_mini_aptos_zip(zip_path: Path) -> Path:
    rows = ["id_code,diagnosis"]
    with zipfile.ZipFile(zip_path, "w") as zf:
        img_idx = 0
        # 5 grades x 6 distinct eyes = 30 images, plus 1 exact duplicate pair (grade 0)
        shared_bytes = _make_synth_fundus(999)
        for grade in range(5):
            for k in range(6):
                img_id = f"synth_g{grade}_{k:02d}"
                rows.append(f"{img_id},{grade}")
                payload = shared_bytes if (grade == 0 and k in (0, 1)) else _make_synth_fundus(100 + img_idx)
                zf.writestr(f"train_images/{img_id}.png", payload)
                img_idx += 1
        zf.writestr("train.csv", "\n".join(rows) + "\n")
        zf.writestr("test.csv", "id_code\ntest_01\ntest_02\n")
    return zip_path


def test_validate_current_repo_reports_exact_missing_phase1_deliverables() -> None:
    report = validate_phase1_artifacts(
        repo_root=".",
        check_authoritative_aptos=True,
        require_runtime_splits=True,
        require_visual_evidence=True,
    )
    # Current repo has the 3 verified audit PNG charts + Notebook 02 safeguard,
    # and honestly flags the unrecovered Colab-disk deliverables as missing.
    assert any("notebook02_safeguard" in p for p in report["passed_checks"])
    assert any("audit_chart:class_distribution.png" in p for p in report["passed_checks"])
    assert any("audit_chart:dimension_distribution.png" in p for p in report["passed_checks"])
    assert any("audit_chart:sample_grid.png" in p for p in report["passed_checks"])
    assert "artifacts/audit/audit_report.json" in report["missing_files"]
    assert "manifests/splits/train_ids.csv" in report["missing_files"]
    assert report["errors"] == []


def test_export_missing_phase1_bundle_and_validate_end_to_end(tmp_path: Path) -> None:
    # Prepare isolated mini-repo mirroring configs + Notebook 02 safeguard
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "notebooks").mkdir(parents=True)
    for cfg_name in ("splits.yaml", "preprocessing.yaml"):
        (repo / "configs" / cfg_name).write_text(
            Path("configs", cfg_name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (repo / "notebooks" / "02_aptos_splits_and_preprocessing.ipynb").write_text(
        Path("notebooks/02_aptos_splits_and_preprocessing.ipynb").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    aptos_zip = _create_mini_aptos_zip(tmp_path / "mini_aptos.zip")
    bundle_zip = tmp_path / "out_bundle.zip"

    res = export_missing_phase1_bundle(
        source_path=aptos_zip,
        repo_root=repo,
        bundle_path=bundle_zip,
        allow_kaggle_download=False,
        check_authoritative_aptos=False,
    )
    assert bundle_zip.exists()
    assert res["validation"]["phase1_complete"] is True
    assert res["validation"]["errors"] == []
    assert res["validation"]["missing_files"] == []

    # Verify bundle contains audit_report.json, 5 ID manifests, 5 runtime split files, 3 visual PNGs
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
    expected = {
        "artifacts/audit/audit_report.json",
        "manifests/splits/train_ids.csv",
        "manifests/splits/val_ids.csv",
        "manifests/splits/test_ids.csv",
        "manifests/splits/split_config_snapshot.yaml",
        "manifests/splits/dataset_metadata.json",
        "artifacts/splits/all_splits.csv",
        "artifacts/splits/train.csv",
        "artifacts/splits/val.csv",
        "artifacts/splits/test.csv",
        "artifacts/splits/split_summary.json",
        "artifacts/splits/visual_largest_duplicate_groups.png",
        "artifacts/splits/visual_label_conflict_groups.png",
        "artifacts/splits/visual_preprocess_quality_preview.png",
        "phase1_validation_report.json",
    }
    assert expected.issubset(names)

    # Re-validate directly with expected_total_rows=30
    recheck = validate_phase1_artifacts(
        repo_root=repo,
        check_authoritative_aptos=False,
        require_runtime_splits=True,
        require_visual_evidence=True,
        expected_total_rows=30,
    )
    assert recheck["phase1_complete"] is True
    assert recheck["details"]["id_manifests"]["total_rows"] == 30
    assert json.loads((repo / "artifacts/audit/audit_report.json").read_text(encoding="utf-8"))[
        "csv_validation"
    ]["valid_labelled_rows"] == 30
    meta = json.loads((repo / "manifests/splits/dataset_metadata.json").read_text(encoding="utf-8"))
    assert meta["provenance"]["mode"] == "reproducible_regeneration"

    # Strict validation MUST fail loudly if authoritative APTOS counts (3662) do not match.
    import pytest

    with pytest.raises(RuntimeError, match="Phase 1 deliverable validation FAILED"):
        export_missing_phase1_bundle(
            source_path=aptos_zip,
            repo_root=repo,
            bundle_path=tmp_path / "should_not_exist.zip",
            allow_kaggle_download=False,
            check_authoritative_aptos=True,
            strict_validation=True,
        )
    assert not (tmp_path / "should_not_exist.zip").exists()
