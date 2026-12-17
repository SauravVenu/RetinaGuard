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
    from ml.training.trainer import (
        load_training_config,
        train_efficientnet,
        verify_checkpoint_compatibility,
    )

    assert callable(load_training_config)
    assert callable(train_efficientnet)
    assert callable(verify_checkpoint_compatibility)

    nb = json.loads(Path("notebooks/03_train_evaluate_gradcam.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    by_id = {c["id"]: "".join(c["source"]) for c in code_cells}
    src = "\n".join(by_id.values())

    assert 'REPO_BRANCH = "phase-3/real-aptos-training"' in src
    assert "run_phase3_preflight" in src
    assert "create_leakage_resistant_splits" not in src
    assert "PREPROCESSED_CACHE_DIR" in src

    # Cell 2 -> Cell 3 -> Cell 4 shared variable & defensive path bootstrap checks.
    cell2 = by_id["cell-02-setup"]
    cell3 = by_id["cell-03-data-and-splits"]
    cell4 = by_id["cell-04-train"]

    assert "REPO_ROOT =" in cell2
    assert "os.chdir(REPO_ROOT)" in cell2
    assert "sys.path.insert(0, repo_str)" in cell2
    assert "from ml.training.trainer import load_training_config" in cell2
    assert 'DEFAULT_DRIVE_CKPT_DIR = Path("/content/drive/MyDrive/RetinaGuard_runs/efficientnet_b0")' in cell2
    assert "CKPT_DIR =" in cell2
    assert "CONFIG_PATH =" in cell2

    assert 'if "REPO_ROOT" not in globals():' in cell3
    assert "sys.path.insert(0, str(REPO_ROOT))" in cell3
    assert "output_dir=CKPT_DIR" in cell3
    assert "config_path=CONFIG_PATH" in cell3

    assert 'if "REPO_ROOT" not in globals():' in cell4
    assert "sys.path.insert(0, str(REPO_ROOT))" in cell4
    assert "from ml.training.trainer import load_training_config, train_efficientnet" in cell4
    assert "output_dir=CKPT_DIR" in cell4
    assert "resume_from=RESUME_CKPT if RESUME_CKPT.is_file() else None" in cell4

    for c in code_cells:
        ast.parse("".join(c["source"]))


def test_drive_checkpoint_detection_t4_compatibility_and_no_silent_overwrite(tmp_path: Path) -> None:
    from ml.preprocessing.fundus import PreprocessingConfig
    from ml.training.cache import build_preprocessed_cache
    from ml.training.model import ModelConfig
    from ml.training.trainer import (
        TrainingConfig,
        load_training_config,
        train_efficientnet,
        verify_checkpoint_compatibility,
    )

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

    # Simulate existing persistent Google Drive checkpoint directory.
    drive_ckpt_dir = tmp_path / "MyDrive" / "RetinaGuard_runs" / "efficientnet_b0"
    prep_cfg = PreprocessingConfig(target_size=224)
    model_cfg = ModelConfig(pretrained=False, image_size=224)

    # Epoch 1 saved under baseline config (batch_size=5).
    res1 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(seed=42, epochs=1, batch_size=5, num_workers=0, mixed_precision=False),
        preprocessing_config=prep_cfg,
        output_dir=drive_ckpt_dir,
        device="cpu",
        verbose=False,
    )
    assert (drive_ckpt_dir / "best_checkpoint.pt").is_file()
    assert (drive_ckpt_dir / "last_checkpoint.pt").is_file()

    # Optimized T4 config (larger batch_size, same EfficientNet-B0/224/5-class architecture).
    t4_cfg_path = tmp_path / "model_training_colab_t4.yaml"
    t4_cfg_path.write_text(
        Path("configs/model_training_colab_t4.yaml")
        .read_text(encoding="utf-8")
        .replace("pretrained: true", "pretrained: false")
        .replace("batch_size: 64", "batch_size: 5")
        .replace("num_workers: 2", "num_workers: 0")
        .replace("mixed_precision: true", "mixed_precision: false"),
        encoding="utf-8",
    )

    # Cell 3 preflight must detect the exact Drive checkpoint dir and confirm T4 compatibility.
    pre = run_phase3_preflight(
        repo_root=".",
        manifest_dir=manifest_dir,
        source_path=zip_path,
        config_path=t4_cfg_path,
        output_dir=drive_ckpt_dir,
        require_gpu=False,
        require_phase1_authoritative=False,
    )
    assert pre["ready_for_real_training"] is True
    assert pre["resume"]["checkpoint_dir"] == str(drive_ckpt_dir)
    assert pre["resume"]["resume_checkpoint_found"] is True
    assert pre["resume"]["best_checkpoint_found"] is True
    assert pre["resume"]["checkpoint_compatibility"]["compatible"] is True

    # Safety guard: refusing to silently overwrite existing checkpoints when resume_from=None.
    with pytest.raises(RuntimeError, match="avoid overwriting existing checkpoints"):
        train_efficientnet(
            source_path=zip_path,
            manifest_dir=manifest_dir,
            model_config=model_cfg,
            training_config=TrainingConfig(seed=42, epochs=2, batch_size=5, num_workers=0, mixed_precision=False),
            preprocessing_config=prep_cfg,
            output_dir=drive_ckpt_dir,
            resume_from=None,
            device="cpu",
            verbose=False,
        )

    # Safety guard: incompatible model config must raise loudly.
    with pytest.raises(RuntimeError, match="incompatible with current ModelConfig"):
        verify_checkpoint_compatibility(
            drive_ckpt_dir / "last_checkpoint.pt",
            ModelConfig(pretrained=False, num_classes=3, image_size=224),
        )

    # Safety guard: corrupt checkpoint file must fail loudly in both verifier and preflight.
    corrupt_dir = tmp_path / "corrupt_ckpts"
    corrupt_dir.mkdir()
    (corrupt_dir / "last_checkpoint.pt").write_bytes(b"not-a-valid-pytorch-checkpoint")
    with pytest.raises(RuntimeError, match="could not be loaded"):
        verify_checkpoint_compatibility(corrupt_dir / "last_checkpoint.pt", model_cfg)
    pre_corrupt = run_phase3_preflight(
        repo_root=".",
        manifest_dir=manifest_dir,
        source_path=zip_path,
        config_path=t4_cfg_path,
        output_dir=corrupt_dir,
        require_gpu=False,
        require_phase1_authoritative=False,
    )
    assert pre_corrupt["ready_for_real_training"] is False
    assert any("Existing checkpoint" in b for b in pre_corrupt["blockers"])

    # Pre-populate cache, then resume Epoch 2 under T4 config and verify cache reuse + resume.
    from dataclasses import replace

    cache_dir = tmp_path / "cache_224"
    build_preprocessed_cache(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        cache_dir=cache_dir,
        preprocessing_config=prep_cfg,
        splits=("train", "val"),
        verbose=False,
    )
    t4_model_cfg, t4_train_cfg, t4_aug_cfg, t4_prep_cfg = load_training_config(t4_cfg_path)
    t4_train_cfg_2ep = replace(t4_train_cfg, epochs=2)
    res2 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=t4_model_cfg,
        training_config=t4_train_cfg_2ep,
        augmentation_config=t4_aug_cfg,
        preprocessing_config=t4_prep_cfg,
        output_dir=drive_ckpt_dir,
        resume_from=res1["last_checkpoint"],
        preprocessed_cache_dir=cache_dir,
        device="cpu",
        verbose=False,
    )
    assert res2["epochs_completed"] == 2
    exp_meta = json.loads(Path(res2["experiment_metadata"]).read_text(encoding="utf-8"))
    assert exp_meta["preprocessed_cache"]["reused_existing"] == 10


def test_deterministic_cache_equivalence_resume_from_uncached_ckpt_and_live_logs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import torch
    from ml.preprocessing.fundus import PreprocessingConfig
    from ml.training.cache import build_preprocessed_cache
    from ml.training.model import ModelConfig
    from ml.training.trainer import TrainingConfig, load_training_config, train_efficientnet
    from ml.training.transforms import build_eval_transform

    # Verify original 15-epoch config is unchanged and T4 config loads cleanly.
    _, base_tr, _, _ = load_training_config("configs/model_training.yaml")
    _, t4_tr, _, _ = load_training_config("configs/model_training_colab_t4.yaml")
    assert base_tr.epochs == 15 and base_tr.batch_size == 32 and base_tr.preprocessed_cache_dir is None
    assert t4_tr.epochs == 15 and t4_tr.batch_size == 64 and t4_tr.preprocessed_cache_dir == "/content/cache_224"

    # Build 15-image synthetic ZIP & manifests
    zip_path = tmp_path / "synth_aptos.zip"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    sample_raw_bytes: bytes | None = None
    with zipfile.ZipFile(zip_path, "w") as zf:
        for split, offset in (("train", 10), ("val", 30), ("test", 50)):
            lines = ["id_code,diagnosis,split,dup_group_id"]
            for g in range(5):
                img_id = f"{split}_g{g}"
                png = _make_png(offset + g)
                if img_id == "train_g0":
                    sample_raw_bytes = png
                zf.writestr(f"train_images/{img_id}.png", png)
                lines.append(f"{img_id},{g},{split},grp_{img_id}")
            (manifest_dir / f"{split}_ids.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    prep_cfg = PreprocessingConfig(target_size=224)
    cache_dir = tmp_path / "cache_224"
    cache_meta = build_preprocessed_cache(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        cache_dir=cache_dir,
        preprocessing_config=prep_cfg,
        splits=("train", "val"),
        verbose=False,
    )
    assert cache_meta["total_images"] == 10
    assert cache_meta["newly_written"] == 10

    # Bit-for-bit tensor equivalence between raw on-the-fly preprocessing and cached 224x224 PNG!
    assert sample_raw_bytes is not None
    raw_rgb = np.asarray(Image.open(io.BytesIO(sample_raw_bytes)).convert("RGB"), dtype=np.uint8)
    cached_rgb = np.asarray(Image.open(cache_dir / "train_g0.png").convert("RGB"), dtype=np.uint8)
    t_raw = build_eval_transform(preprocessing_config=prep_cfg, skip_opencv_preprocessing=False)(raw_rgb)
    t_cached = build_eval_transform(preprocessing_config=prep_cfg, skip_opencv_preprocessing=True)(cached_rgb)
    assert torch.equal(t_raw, t_cached)

    # Config drift guard must refuse reusing a cache built with different PreprocessingConfig.
    with pytest.raises(ValueError, match="different PreprocessingConfig"):
        build_preprocessed_cache(
            source_path=zip_path,
            manifest_dir=manifest_dir,
            cache_dir=cache_dir,
            preprocessing_config=PreprocessingConfig(target_size=256),
            splits=("train", "val"),
            verbose=False,
        )

    # Simulate user's exact Colab scenario:
    # Epoch 1 runs uncached (produces best_checkpoint.pt & last_checkpoint.pt),
    # then Epoch 2 resumes seamlessly from that exact last_checkpoint.pt using the 224x224 cache!
    ckpt_dir = tmp_path / "ckpts"
    model_cfg = ModelConfig(pretrained=False, image_size=224)
    res1 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(seed=42, epochs=1, batch_size=5, num_workers=0, mixed_precision=False),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        device="cpu",
        verbose=True,
    )
    res2 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(seed=42, epochs=2, batch_size=5, num_workers=0, mixed_precision=False),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        resume_from=res1["last_checkpoint"],
        preprocessed_cache_dir=cache_dir,
        device="cpu",
        verbose=True,
    )
    captured = capsys.readouterr().out
    assert "Epoch 01/01" in captured
    assert "Resuming from" in captured
    assert "Epoch 02/02" in captured
    assert res2["epochs_completed"] == 2
    assert Path(res2["best_checkpoint"]).is_file()
    exp_meta = json.loads(Path(res2["experiment_metadata"]).read_text(encoding="utf-8"))
    assert exp_meta["preprocessed_cache"]["reused_existing"] == 10

