"""Unit tests for Phase 11 Experiment E3 (300x300 higher-resolution configuration)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.preprocessing.fundus import PreprocessingConfig
from ml.training.cache import build_preprocessed_cache, compute_preprocessing_fingerprint
from ml.training.model import ModelConfig, build_model
from ml.training.trainer import load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_e3_config_propagates_300_resolution_and_zero_ordinal_weight() -> None:
    m3, t3, a3, p3 = load_training_config(REPO_ROOT / "configs" / "model_training_e3.yaml")
    m1, t1, a1, p1 = load_training_config(REPO_ROOT / "configs" / "model_training_e1.yaml")

    assert m3.image_size == 300
    assert p3.target_size == 300
    assert t3.ordinal_loss_weight == 0.0
    assert t3.class_weight_mode == "inverse_sqrt"
    assert pytest.approx(t3.label_smoothing, abs=1e-6) == 0.05
    assert t3.batch_size == 64
    assert t3.seed == 42
    assert t3.selection_metric == "macro_f1"
    assert t3.checkpoint_dir == "artifacts/experiments/e3"
    assert t3.preprocessed_cache_dir == "/content/cache_300"

    # Augmentations must match E1 identically.
    assert a3 == a1
    # E1 must remain untouched at 224.
    assert m1.image_size == 224
    assert p1.target_size == 224
    assert t1.ordinal_loss_weight == 0.0


def test_e2_config_remains_unchanged() -> None:
    m2, t2, _, p2 = load_training_config(REPO_ROOT / "configs" / "model_training_e2.yaml")
    assert m2.image_size == 224
    assert p2.target_size == 224
    assert t2.ordinal_loss_weight == 1.0
    assert t2.checkpoint_dir == "artifacts/experiments/e2"


def test_efficientnet_b0_forward_and_backward_at_300x300() -> None:
    cfg = ModelConfig(
        architecture="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        dropout=0.30,
        image_size=300,
    )
    model = build_model(cfg)
    model.train()
    x = torch.randn(2, 3, 300, 300)
    y = torch.tensor([0, 4], dtype=torch.long)
    logits = model(x)
    assert logits.shape == (2, 5)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert torch.isfinite(loss)


def test_cache_fingerprint_isolates_224_and_300(tmp_path: Path) -> None:
    cfg_224 = PreprocessingConfig(target_size=224)
    cfg_300 = PreprocessingConfig(target_size=300)
    sha_224 = compute_preprocessing_fingerprint(cfg_224)
    sha_300 = compute_preprocessing_fingerprint(cfg_300)
    assert sha_224 != sha_300

    # Simulate an existing 224 cache directory and verify 300 rejects it loudly.
    cache_dir = tmp_path / "cache_224"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "cache_manifest.json").write_text(
        json.dumps({"preprocessing_config_sha256": sha_224}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different PreprocessingConfig"):
        build_preprocessed_cache(
            source_path=tmp_path,
            manifest_dir=REPO_ROOT / "manifests" / "splits",
            cache_dir=cache_dir,
            preprocessing_config=cfg_300,
            splits=("train", "val"),
            verbose=False,
        )
