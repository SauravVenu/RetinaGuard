"""Phase 2: Five-class EfficientNet-B0 architecture and checkpoint interface.

Provides a clean, inference-compatible PyTorch wrapper around torchvision's
pretrained EfficientNet-B0 with:
- Five-class classification head mapping outputs 0..4 to ICDR DR grades.
- Explicit target convolutional layer accessor for Phase 5 Grad-CAM.
- Self-contained checkpoint serialization storing weights, model/preprocessing
  config, normalization stats, and validation metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

DR_GRADE_NAMES: dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the RetinaGuard EfficientNet-B0 classifier."""

    architecture: str = "efficientnet_b0"
    num_classes: int = 5
    pretrained: bool = True
    dropout: float = 0.30
    image_size: int = 224
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def load_model_config(
    config_path: str | Path = "configs/model_training.yaml",
) -> ModelConfig:
    """Load ``ModelConfig`` from the project YAML configuration file."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    model_sec = data.get("model", {})
    prep_sec = data.get("preprocessing", {})
    mean = tuple(float(v) for v in prep_sec.get("normalization_mean", [0.485, 0.456, 0.406]))
    std = tuple(float(v) for v in prep_sec.get("normalization_std", [0.229, 0.224, 0.225]))
    return ModelConfig(
        architecture=str(model_sec.get("architecture", "efficientnet_b0")),
        num_classes=int(model_sec.get("num_classes", 5)),
        pretrained=bool(model_sec.get("pretrained", True)),
        dropout=float(model_sec.get("dropout", 0.30)),
        image_size=int(prep_sec.get("image_size", 224)),
        normalization_mean=(mean[0], mean[1], mean[2]),
        normalization_std=(std[0], std[1], std[2]),
    )


class RetinaGuardEfficientNet(nn.Module):
    """Pretrained EfficientNet-B0 adapted for five-class DR severity grading."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        if self.config.architecture != "efficientnet_b0":
            raise ValueError(
                f"Unsupported architecture '{self.config.architecture}'. "
                "Phase 2 primary implementation supports 'efficientnet_b0'."
            )
        if self.config.num_classes != 5:
            raise ValueError(
                f"Expected 5 ICDR DR classes, got num_classes={self.config.num_classes}."
            )

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if self.config.pretrained else None
        backbone = efficientnet_b0(weights=weights)

        # Replace final classifier head while keeping dropout regularization.
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=self.config.dropout, inplace=True),
            nn.Linear(in_features, self.config.num_classes),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape ``(B, 5)``."""
        return self.backbone(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized softmax probabilities of shape ``(B, 5)``."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last spatial convolutional block for Phase 5 Grad-CAM.

        For ``torchvision.models.efficientnet_b0``, ``features[-1]`` is the final
        Conv2dNormActivation block producing ``(B, 1280, 7, 7)`` feature maps for
        224x224 inputs immediately prior to global average pooling.
        """
        return self.backbone.features[-1]


def build_model(config: ModelConfig | None = None) -> RetinaGuardEfficientNet:
    """Factory function constructing ``RetinaGuardEfficientNet`` from config."""
    return RetinaGuardEfficientNet(config=config)


def save_model_checkpoint(
    model: RetinaGuardEfficientNet,
    checkpoint_path: str | Path,
    *,
    epoch: int,
    metrics: dict[str, Any] | None = None,
    optimizer_state_dict: dict[str, Any] | None = None,
    scheduler_state_dict: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a self-contained checkpoint including config and evaluation metadata."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": asdict(model.config),
        "class_names": DR_GRADE_NAMES,
        "epoch": int(epoch),
        "metrics": metrics or {},
        "extra_metadata": extra_metadata or {},
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if scheduler_state_dict is not None:
        payload["scheduler_state_dict"] = scheduler_state_dict

    torch.save(payload, out_path)
    return out_path


def load_model_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[RetinaGuardEfficientNet, dict[str, Any]]:
    """Load a saved ``RetinaGuardEfficientNet`` checkpoint for evaluation or inference.

    Always instantiates the backbone with ``pretrained=False`` before loading
    ``model_state_dict`` so offline inference never attempts to download ImageNet
    weights from the internet.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    payload = torch.load(path, map_location=map_location, weights_only=False)
    raw_cfg = dict(payload.get("model_config", {}))
    mean = tuple(float(v) for v in raw_cfg.get("normalization_mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in raw_cfg.get("normalization_std", (0.229, 0.224, 0.225)))

    cfg = ModelConfig(
        architecture=str(raw_cfg.get("architecture", "efficientnet_b0")),
        num_classes=int(raw_cfg.get("num_classes", 5)),
        pretrained=False,  # Weights come directly from checkpoint state_dict
        dropout=float(raw_cfg.get("dropout", 0.30)),
        image_size=int(raw_cfg.get("image_size", 224)),
        normalization_mean=(mean[0], mean[1], mean[2]),
        normalization_std=(std[0], std[1], std[2]),
    )
    model = RetinaGuardEfficientNet(config=cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_location)
    model.eval()
    return model, payload
