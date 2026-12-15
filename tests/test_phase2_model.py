"""Phase 2 tests: EfficientNet-B0 model, transforms, leakage guards, training, tracking, evaluation.

All training/evaluation tests below run strictly on synthetic retinal fundus fixtures
to remain clearly separated from real APTOS 2019 GPU training.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights

from ml.evaluation.evaluator import evaluate_internal_test
from ml.evaluation.metrics import compute_classification_metrics
from ml.preprocessing.fundus import PreprocessingConfig
from ml.training import model as model_module
from ml.training.dataset import (
    check_training_readiness,
    create_dataloaders,
    validate_manifest_isolation,
)
from ml.training.model import (
    DR_GRADE_NAMES,
    ModelConfig,
    build_model,
    load_model_checkpoint,
    load_model_config,
    save_model_checkpoint,
)
from ml.training.trainer import (
    TrainingConfig,
    load_training_config,
    train_efficientnet,
)
from ml.training.transforms import (
    AugmentationConfig,
    build_eval_transform,
    build_train_transform,
)


def _make_png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((160, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 80), 65, (160, 95, 50), -1)
    cv2.circle(img, (80 + int(rng.integers(-15, 15)), 80), 12, (240, 220, 150), -1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _create_synthetic_phase1_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 15-image synthetic APTOS-format ZIP and leakage-free manifests."""
    zip_path = tmp_path / "aptos_synthetic_fixture.zip"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()

    with zipfile.ZipFile(zip_path, "w") as zf:
        for split, offset in (("train", 0), ("val", 20), ("test", 40)):
            lines = ["id_code,diagnosis,split,dup_group_id"]
            for g in range(5):
                img_id = f"{split}_g{g}"
                zf.writestr(f"train_images/{img_id}.png", _make_png(offset + g))
                lines.append(f"{img_id},{g},{split},grp_{img_id}")
            (manifest_dir / f"{split}_ids.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return zip_path, manifest_dir


def test_config_and_pretrained_imagenet_weights_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    model_cfg, train_cfg, aug_cfg, prep_cfg = load_training_config("configs/model_training.yaml")
    assert model_cfg.architecture == "efficientnet_b0"
    assert model_cfg.num_classes == 5
    assert model_cfg.pretrained is True
    assert model_cfg.dropout == 0.30
    assert train_cfg.seed == 42
    assert train_cfg.use_class_weights is True
    assert train_cfg.grad_clip_norm == 1.0
    assert train_cfg.early_stopping_patience == 4
    assert train_cfg.selection_metric == "macro_f1"
    assert aug_cfg.horizontal_flip_prob == 0.5
    assert prep_cfg.target_size == 224

    # Verify pretrained=True requests ImageNet-1K weights without downloading over the network.
    captured_weights: list[object] = []
    real_ctor = model_module.efficientnet_b0

    def _mock_efficientnet_b0(*, weights=None):
        captured_weights.append(weights)
        return real_ctor(weights=None)

    monkeypatch.setattr(model_module, "efficientnet_b0", _mock_efficientnet_b0)
    model = build_model(model_cfg)
    assert captured_weights == [EfficientNet_B0_Weights.IMAGENET1K_V1]
    assert isinstance(model.get_gradcam_target_layer(), torch.nn.Module)


def test_efficientnet_b0_forward_pass_probs_and_gradcam_layer() -> None:
    cfg = load_model_config("configs/model_training.yaml")
    assert cfg.architecture == "efficientnet_b0"
    assert cfg.num_classes == 5

    # Use pretrained=False in offline tests so no network download is needed.
    offline_cfg = ModelConfig(
        architecture=cfg.architecture,
        num_classes=cfg.num_classes,
        pretrained=False,
        dropout=cfg.dropout,
        image_size=cfg.image_size,
    )
    model = build_model(offline_cfg)
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
        probs = model.predict_proba(x)

    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()
    assert probs.shape == (2, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert isinstance(model.get_gradcam_target_layer(), torch.nn.Module)
    assert len(DR_GRADE_NAMES) == 5


def test_checkpoint_save_and_reload_produces_identical_logits(tmp_path: Path) -> None:
    cfg = ModelConfig(pretrained=False)
    model = build_model(cfg)
    model.eval()

    ckpt_path = tmp_path / "best_efficientnet_b0.pt"
    save_model_checkpoint(model, ckpt_path, epoch=3, metrics={"val_macro_f1": 0.71})

    reloaded, payload = load_model_checkpoint(ckpt_path, map_location="cpu")
    assert payload["epoch"] == 3
    assert payload["metrics"]["val_macro_f1"] == 0.71

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)


def test_separate_transforms_and_zip_manifest_dataloaders(tmp_path: Path) -> None:
    zip_path, manifest_dir = _create_synthetic_phase1_fixture(tmp_path)

    prep_cfg = PreprocessingConfig(target_size=224)
    train_tf = build_train_transform(
        preprocessing_config=prep_cfg,
        augmentation_config=AugmentationConfig(),
    )
    eval_tf = build_eval_transform(preprocessing_config=prep_cfg)

    # Eval transform must be strictly deterministic.
    sample_rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.circle(sample_rgb, (80, 80), 60, (150, 90, 45), -1)
    assert torch.equal(eval_tf(sample_rgb), eval_tf(sample_rgb))

    loaders = create_dataloaders(
        manifest_dir=manifest_dir,
        source_path=zip_path,
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=3,
        num_workers=0,
        seed=42,
    )
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape == (3, 3, 224, 224)
    assert batch["label"].shape == (3,)
    assert len(batch["id_code"]) == 3


def test_phase1_leakage_and_unlabelled_test_safeguards_enforced(tmp_path: Path) -> None:
    _, manifest_dir = _create_synthetic_phase1_fixture(tmp_path)
    summary = validate_manifest_isolation(manifest_dir)
    assert summary["leakage_verified"] is True
    assert summary["total_rows"] == 15

    # 1. Duplicate-group leakage across train & val must fail loudly.
    val_path = manifest_dir / "val_ids.csv"
    original_val = val_path.read_text(encoding="utf-8")
    val_path.write_text(original_val.replace("grp_val_g0", "grp_train_g0"), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate-group leakage"):
        validate_manifest_isolation(manifest_dir)
    val_path.write_text(original_val, encoding="utf-8")

    # 2. Image ID overlap across train & test must fail loudly.
    test_path = manifest_dir / "test_ids.csv"
    original_test = test_path.read_text(encoding="utf-8")
    test_path.write_text(original_test.replace("test_g0", "train_g0"), encoding="utf-8")
    with pytest.raises(ValueError, match="Image ID leakage"):
        validate_manifest_isolation(manifest_dir)

    # 3. Unlabelled competition test.csv (missing diagnosis column) must fail loudly.
    test_path.write_text("id_code\ncomp_test_001\ncomp_test_002\n", encoding="utf-8")
    with pytest.raises(ValueError, match="diagnosis"):
        validate_manifest_isolation(manifest_dir)
    test_path.write_text(original_test, encoding="utf-8")

    # 4. Mismatched split label inside val_ids.csv must fail loudly.
    val_path.write_text(original_val.replace(",val,", ",train,", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Split label mismatch"):
        validate_manifest_isolation(manifest_dir)


def test_training_experiment_tracking_resume_early_stopping_and_evaluation(tmp_path: Path) -> None:
    zip_path, manifest_dir = _create_synthetic_phase1_fixture(tmp_path)
    ckpt_dir = tmp_path / "exp_run"
    model_cfg = ModelConfig(pretrained=False, image_size=224)
    prep_cfg = PreprocessingConfig(target_size=224)

    # Epoch 1 run
    res1 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(
            seed=42,
            epochs=1,
            batch_size=5,
            num_workers=0,
            mixed_precision=False,
            use_class_weights=True,
            grad_clip_norm=1.0,
            early_stopping_patience=1,
        ),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        device="cpu",
    )
    assert Path(res1["experiment_metadata"]).is_file()
    assert Path(res1["config_snapshot"]).is_file()
    assert Path(res1["training_history"]).is_file()
    assert Path(res1["best_checkpoint"]).is_file()
    assert Path(res1["last_checkpoint"]).is_file()

    # Verify experiment tracking fields (seed, hardware, per-epoch weighted_f1 & per_class).
    exp_meta = json.loads(Path(res1["experiment_metadata"]).read_text(encoding="utf-8"))
    assert exp_meta["seed"] == 42
    assert exp_meta["manifest_isolation"]["leakage_verified"] is True
    assert "torch_version" in exp_meta["runtime"]
    assert "device" in exp_meta["runtime"]
    hist1 = json.loads(Path(res1["training_history"]).read_text(encoding="utf-8"))
    assert len(hist1) == 1
    assert "val_weighted_f1" in hist1[0]
    assert len(hist1[0]["val_per_class"]) == 5

    # Resume up to epoch 3 with patience=1; verify best_validation_metrics stays populated
    # even if resumed epochs do not improve over epoch 1.
    res2 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(
            seed=42,
            epochs=3,
            batch_size=5,
            num_workers=0,
            mixed_precision=False,
            use_class_weights=True,
            grad_clip_norm=1.0,
            early_stopping_patience=1,
        ),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        resume_from=res1["last_checkpoint"],
        device="cpu",
    )
    assert res2["epochs_completed"] >= 2
    assert res2["best_validation_metrics"].get("confusion_matrix") is not None
    assert len(res2["best_validation_metrics"]["per_class"]) == 5

    # Internal evaluation on synthetic held-out split verifies all required metrics.
    eval_report = evaluate_internal_test(
        checkpoint_path=res2["best_checkpoint"],
        manifest_dir=manifest_dir,
        source_path=zip_path,
        output_dir=tmp_path / "eval_out",
        batch_size=5,
        device="cpu",
    )
    m = eval_report["metrics"]
    for key in (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "quadratic_weighted_kappa",
        "per_class",
        "confusion_matrix",
    ):
        assert key in m
    assert len(m["confusion_matrix"]) == 5 and len(m["confusion_matrix"][0]) == 5
    assert Path(eval_report["artifacts"]["confusion_matrix_png"]).is_file()


def test_metrics_computation_covers_weighted_f1_per_class_and_confusion_matrix() -> None:
    y_true = [0, 0, 1, 2, 3, 4]
    y_pred = [0, 0, 1, 2, 2, 4]
    res = compute_classification_metrics(y_true, y_pred, num_classes=5)
    assert 0.0 <= res["accuracy"] <= 1.0
    assert 0.0 <= res["macro_f1"] <= 1.0
    assert 0.0 <= res["weighted_f1"] <= 1.0
    assert 0.0 <= res["balanced_accuracy"] <= 1.0
    assert -1.0 <= res["quadratic_weighted_kappa"] <= 1.0
    assert len(res["per_class"]) == 5
    assert np.asarray(res["confusion_matrix"]).sum() == len(y_true)


def test_real_training_readiness_verifies_phase1_manifests_and_local_gpu_status() -> None:
    readiness = check_training_readiness(manifest_dir="manifests/splits")
    assert readiness["missing_manifests"] == []
    assert readiness["manifest_isolation"]["leakage_verified"] is True
    assert readiness["manifest_isolation"]["total_rows"] == 3662
    assert readiness["manifest_isolation"]["split_counts"] == {
        "train": 2618,
        "val": 518,
        "test": 526,
    }
    assert readiness["dataset_source_found"] is None
    assert readiness["ready_for_real_training"] is False
    assert len(readiness["blockers"]) >= 1
