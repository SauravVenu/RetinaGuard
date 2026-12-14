"""Phase 2 tests: EfficientNet-B0 architecture, transforms, checkpointing, and DataLoaders."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from ml.preprocessing.fundus import PreprocessingConfig
from ml.training.dataset import create_dataloaders
from ml.training.model import (
    DR_GRADE_NAMES,
    ModelConfig,
    build_model,
    load_model_checkpoint,
    load_model_config,
    save_model_checkpoint,
)
from ml.training.transforms import build_eval_transform, build_train_transform


def _make_png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((160, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 80), 65, (160, 95, 50), -1)
    cv2.circle(img, (80 + int(rng.integers(-15, 15)), 80), 12, (240, 220, 150), -1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def test_efficientnet_b0_forward_pass_probs_and_gradcam_layer() -> None:
    cfg = load_model_config("configs/model_training.yaml")
    assert cfg.architecture == "efficientnet_b0"
    assert cfg.num_classes == 5

    # Use pretrained=False in local offline tests so no network download is needed.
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
    zip_path = tmp_path / "aptos_mini.zip"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()

    with zipfile.ZipFile(zip_path, "w") as zf:
        for split, offset in (("train", 0), ("val", 10), ("test", 20)):
            lines = ["id_code,diagnosis,split,dup_group_id"]
            for g in range(5):
                img_id = f"{split}_g{g}"
                zf.writestr(f"train_images/{img_id}.png", _make_png(offset + g))
                lines.append(f"{img_id},{g},{split},grp_{img_id}")
            (manifest_dir / f"{split}_ids.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    prep_cfg = PreprocessingConfig(target_size=224)
    train_tf = build_train_transform(preprocessing_config=prep_cfg)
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
