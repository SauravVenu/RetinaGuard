"""Unit tests for Phase 11 Experiment E1 training pipeline upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml.preprocessing.isolation import compute_train_class_weights
from ml.training.dataset import load_manifest_rows
from ml.training.trainer import load_training_config
from ml.training.transforms import (
    AugmentationConfig,
    RandomGammaTransform,
    RandomWhiteBalanceTransform,
    build_eval_transform,
    build_train_transform,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_inverse_sqrt_class_weights_are_tempered_and_mean_one() -> None:
    """Inverse-sqrt weights must be strictly less extreme than linear inverse weights."""
    rows = load_manifest_rows(REPO_ROOT / "manifests" / "splits" / "train_ids.csv")
    for r in rows:
        r["split"] = "train"

    w_inv = compute_train_class_weights(rows, num_classes=5, strict_train_only=True, mode="inverse")
    w_sqrt = compute_train_class_weights(rows, num_classes=5, strict_train_only=True, mode="inverse_sqrt")

    assert pytest.approx(sum(w_inv.values()) / 5.0, abs=1e-4) == 1.0
    assert pytest.approx(sum(w_sqrt.values()) / 5.0, abs=1e-4) == 1.0

    # Grade 0 is majority class -> tempered weight should be higher than linear inverse weight.
    assert w_sqrt[0] > w_inv[0]
    # Grade 3 is rarest class -> tempered weight should be lower than linear inverse weight.
    assert w_sqrt[3] < w_inv[3]
    # Max/min ratio should be compressed (square root of original ratio).
    ratio_inv = max(w_inv.values()) / min(w_inv.values())
    ratio_sqrt = max(w_sqrt.values()) / min(w_sqrt.values())
    assert pytest.approx(ratio_sqrt, rel=1e-3) == ratio_inv ** 0.5


def test_invalid_class_weight_mode_raises() -> None:
    rows = [{"id_code": f"img_{i}", "diagnosis": i % 5, "split": "train"} for i in range(5)]
    with pytest.raises(ValueError, match="Unsupported class weight mode"):
        compute_train_class_weights(rows, num_classes=5, mode="invalid_mode")


def test_e1_config_loads_expected_hyperparameters() -> None:
    model_cfg, train_cfg, aug_cfg, prep_cfg = load_training_config(
        REPO_ROOT / "configs" / "model_training_e1.yaml"
    )
    assert model_cfg.architecture == "efficientnet_b0"
    assert model_cfg.num_classes == 5
    assert model_cfg.image_size == 224
    assert prep_cfg.target_size == 224

    assert train_cfg.class_weight_mode == "inverse_sqrt"
    assert pytest.approx(train_cfg.label_smoothing, abs=1e-6) == 0.05
    assert train_cfg.selection_metric == "macro_f1"
    assert train_cfg.checkpoint_dir == "artifacts/experiments/e1"

    assert aug_cfg.brightness_jitter == 0.20
    assert aug_cfg.contrast_jitter == 0.20
    assert aug_cfg.saturation_jitter == 0.15
    assert aug_cfg.hue_jitter == 0.03
    assert aug_cfg.gamma_range == (0.80, 1.25)
    assert aug_cfg.gamma_prob == 0.5
    assert aug_cfg.channel_gain_range == (0.90, 1.10)
    assert aug_cfg.white_balance_prob == 0.5


def test_e1_augmentations_train_only_and_val_deterministic() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(30, 220, size=(224, 224, 3), dtype=np.uint8)

    aug_cfg = AugmentationConfig(
        horizontal_flip_prob=0.5,
        vertical_flip_prob=0.5,
        rotation_degrees=15.0,
        brightness_jitter=0.20,
        contrast_jitter=0.20,
        saturation_jitter=0.15,
        hue_jitter=0.03,
        gamma_range=(0.80, 1.25),
        gamma_prob=1.0,
        channel_gain_range=(0.90, 1.10),
        white_balance_prob=1.0,
    )
    train_tf = build_train_transform(
        augmentation_config=aug_cfg,
        skip_opencv_preprocessing=True,
    )
    eval_tf = build_eval_transform(skip_opencv_preprocessing=True)

    # Validation must be 100% deterministic across repeated calls.
    v1 = eval_tf(img)
    v2 = eval_tf(img)
    assert v1.shape == (3, 224, 224)
    assert torch.equal(v1, v2)

    # Training pipeline must apply stochastic colour/illumination transforms.
    torch.manual_seed(1)
    t1 = train_tf(img)
    torch.manual_seed(2)
    t2 = train_tf(img)
    assert t1.shape == (3, 224, 224)
    assert not torch.equal(t1, t2)
    assert not torch.equal(t1, v1)


def test_gamma_and_white_balance_bounds() -> None:
    with pytest.raises(ValueError):
        RandomGammaTransform(gamma_range=(0.0, 1.2), p=0.5)
    with pytest.raises(ValueError):
        RandomWhiteBalanceTransform(gain_range=(1.2, 0.9), p=0.5)
