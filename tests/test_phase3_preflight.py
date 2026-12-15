"""Phase 3 preflight, gating, storage/GPU estimation, and resumable runner tests."""

from __future__ import annotations

import ast
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ml.training.phase3_runner import run_phase3_preflight, run_phase3_real_training


def _make_png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((160, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 80), 65, (155, 92, 48), -1)
    cv2.circle(img, (85 + int(rng.integers(-15, 15)), 80), 12, (240, 220, 150), -1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def test_phase3_preflight_passes_phase1_gate_and_blocks_only_on_local_aptos_and_gpu() -> None:
    report = run_phase3_preflight(repo_root=".")
    assert report["phase1_validator"]["status"] == "COMPLETE"
    assert report["phase1_validator"]["missing_files"] == []
    assert report["phase1_validator"]["errors"] == []
    assert report["manifest_isolation"]["leakage_verified"] is True
    assert report["manifest_isolation"]["total_rows"] == 3662
    assert report["manifest_isolation"]["split_counts"] == {
        "train": 2618,
        "val": 518,
        "test": 526,
    }
    assert report["ready_for_real_training"] is False
    assert report["status"] == "BLOCKED"
    assert report["dataset_integrity"]["readable_train_csv"] is False
    assert report["storage"]["free_gb"] > 0
    assert report["baseline_experiment_config"]["model"]["architecture"] == "efficientnet_b0"
    assert report["baseline_experiment_config"]["training"]["seed"] == 42
    assert len(report["blockers"]) == 2  # Missing local APTOS archive + no local CUDA GPU

    with pytest.raises(RuntimeError, match="Phase 3 real training BLOCKED"):
        run_phase3_real_training(repo_root=".")


def test_phase3_preflight_and_resumable_runner_on_synthetic_fixture(tmp_path: Path) -> None:
    zip_path = tmp_path / "synth_aptos.zip"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()

    train_csv_rows = ["id_code,diagnosis"]
    with zipfile.ZipFile(zip_path, "w") as zf:
        for split, offset in (("train", 10), ("val", 30), ("test", 50)):
            lines = ["id_code,diagnosis,split,dup_group_id"]
            for g in range(5):
                img_id = f"{split}_g{g}"
                zf.writestr(f"train_images/{img_id}.png", _make_png(offset + g))
                lines.append(f"{img_id},{g},{split},grp_{img_id}")
                train_csv_rows.append(f"{img_id},{g}")
            (manifest_dir / f"{split}_ids.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        zf.writestr("train.csv", "\n".join(train_csv_rows) + "\n")

    # Write offline test config with pretrained=False & 1 epoch
    cfg_path = tmp_path / "model_training.yaml"
    cfg_path.write_text(
        Path("configs/model_training.yaml")
        .read_text(encoding="utf-8")
        .replace("pretrained: true", "pretrained: false")
        .replace("batch_size: 32", "batch_size: 5")
        .replace("num_workers: 2", "num_workers: 0")
        .replace("mixed_precision: true", "mixed_precision: false"),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "ckpts"
    pre = run_phase3_preflight(
        repo_root=".",
        manifest_dir=manifest_dir,
        source_path=zip_path,
        config_path=cfg_path,
        output_dir=ckpt_dir,
        require_gpu=False,
        require_phase1_authoritative=False,
    )
    assert pre["ready_for_real_training"] is True
    assert pre["dataset_integrity"]["readable_train_csv"] is True
    assert pre["resume"]["resume_checkpoint_found"] is False

    res1 = run_phase3_real_training(
        repo_root=".",
        manifest_dir=manifest_dir,
        source_path=zip_path,
        config_path=cfg_path,
        output_dir=ckpt_dir,
        require_gpu=False,
        require_phase1_authoritative=False,
        epochs_override=1,
    )
    assert Path(res1["preflight_report"]).is_file()
    assert Path(res1["last_checkpoint"]).is_file()
    assert Path(res1["training_curves"]).is_file()
    assert Path(res1["training_curves"]).stat().st_size > 0

    # Preflight now detects resumable last_checkpoint.pt automatically
    pre2 = run_phase3_preflight(
        repo_root=".",
        manifest_dir=manifest_dir,
        source_path=zip_path,
        config_path=cfg_path,
        output_dir=ckpt_dir,
        require_gpu=False,
        require_phase1_authoritative=False,
    )
    assert pre2["resume"]["resume_checkpoint_found"] is True


def test_notebook03_enforces_phase3_preflight_and_no_silent_splits() -> None:
    nb = json.loads(Path("notebooks/03_train_evaluate_gradcam.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    src = "\n".join("".join(c["source"]) for c in code_cells)
    assert 'REPO_BRANCH = "phase-3/real-aptos-training"' in src
    assert "run_phase3_preflight" in src
    assert "create_leakage_resistant_splits" not in src
    for c in code_cells:
        ast.parse("".join(c["source"]))
