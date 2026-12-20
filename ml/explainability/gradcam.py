"""Phase 5: Grad-CAM visual explainability for RetinaGuard EfficientNet-B0.

Computes class-discriminative spatial attribution maps from the final
convolutional block (``backbone.features[-1]``) of ``RetinaGuardEfficientNet``
and synthesizes OpenCV RGB overlays.

Important scientific limitation:
Grad-CAM highlights coarse spatial regions (7x7 upsampled to 224x224) that
most strongly influenced the model's logit for a chosen class. It is a model
debugging and interpretability aid — NOT proof of clinical lesion localization
or medical diagnostic accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.training.model import DR_GRADE_NAMES, RetinaGuardEfficientNet


class EfficientNetGradCAM:
    """Grad-CAM engine bound cleanly to ``RetinaGuardEfficientNet`` via context hooks."""

    def __init__(
        self,
        model: RetinaGuardEfficientNet,
        target_layer: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer or model.get_gradcam_target_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[Any] = []

    def _register_hooks(self) -> None:
        self.remove_hooks()

        def _forward_hook(_module, _inp, output) -> None:
            self._activations = output.detach()

        def _backward_hook(_module, _grad_in, grad_out) -> None:
            self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(_forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(_backward_hook))

    def remove_hooks(self) -> None:
        """Detach registered PyTorch hooks to prevent memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._activations = None
        self._gradients = None

    def __enter__(self) -> "EfficientNetGradCAM":
        self._register_hooks()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
        output_size: tuple[int, int] = (224, 224),
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized ``[0, 1]`` Grad-CAM heatmap for a single input tensor.

        Args:
            input_tensor: Normalized tensor of shape ``(1, 3, H, W)``.
            target_class: Optional class index ``0..4``; defaults to predicted argmax.
            output_size: Spatial ``(H, W)`` size for the upsampled heatmap.

        Returns:
            ``(heatmap_01, resolved_target_class, probabilities_5)``
        """
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(
                f"Grad-CAM expects a single-image batch (1, 3, H, W), got {tuple(input_tensor.shape)}"
            )

        was_training = self.model.training
        self.model.eval()
        hooks_registered_here = len(self._handles) == 0
        if hooks_registered_here:
            self._register_hooks()

        try:
            x = input_tensor.detach().clone().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)

            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
            probs_np = probs[0].detach().cpu().numpy().astype(np.float64)

            resolved_class = (
                int(target_class) if target_class is not None else int(np.argmax(probs_np))
            )
            if not (0 <= resolved_class < logits.shape[-1]):
                raise ValueError(f"target_class {resolved_class} out of range 0..{logits.shape[-1]-1}")

            score = logits[0, resolved_class]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            # Global-average-pool gradients over spatial dimensions (H', W').
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = torch.sum(weights * self._activations, dim=1, keepdim=True)  # (1, 1, H', W')
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)

            cam_np = cam[0, 0].detach().cpu().numpy().astype(np.float32)
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                heatmap_01 = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                heatmap_01 = np.zeros(output_size, dtype=np.float32)
            return heatmap_01, resolved_class, probs_np
        finally:
            self.model.zero_grad(set_to_none=True)
            if hooks_registered_here:
                self.remove_hooks()
            if was_training:
                self.model.train()


def overlay_gradcam_on_image(
    base_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a ``[0, 1]`` Grad-CAM heatmap over an RGB ``uint8`` fundus image."""
    h, w = base_rgb.shape[:2]
    hm = np.clip(heatmap_01, 0.0, 1.0)
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)

    hm_u8 = np.uint8(np.rint(hm * 255.0))
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base_rgb.astype(np.uint8), 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blended


def save_gradcam_comparison(
    original_rgb: np.ndarray,
    preprocessed_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    *,
    id_code: str,
    pred_grade: int,
    confidence: float,
    output_path: str | Path,
    true_grade: int | None = None,
) -> Path:
    """Save a 3-panel Original | Preprocessed | Grad-CAM visual explanation figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=135)
    axes[0].imshow(original_rgb)
    axes[0].set_title(f"Original Fundus\n{id_code}", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(preprocessed_rgb)
    axes[1].set_title("Preprocessed (224x224)", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(overlay_rgb)
    true_str = f"True: G{true_grade} ({DR_GRADE_NAMES[true_grade]}) | " if true_grade is not None else ""
    axes[2].set_title(
        f"Grad-CAM Overlay\n{true_str}Pred: G{pred_grade} ({DR_GRADE_NAMES[pred_grade]}, {confidence:.1%})",
        fontsize=9,
    )
    axes[2].axis("off")

    fig.suptitle(
        "RetinaGuard Grad-CAM Explanation (Research Prototype — Not Clinical Diagnostic Evidence)",
        fontsize=9.5,
        y=0.98,
    )
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
