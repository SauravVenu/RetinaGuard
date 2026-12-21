"""Ordinal-aware hybrid loss functions for five-class DR severity grading.

Implements the Experiment E2 hybrid objective:
    L_ord = w_y * sum_{k=0}^{C-1} p_k * ((k - y) / (C - 1))^2
    L_E2  = L_weighted_CE + ordinal_weight * L_ord

Design guarantees:
- Uses expected squared grade distance (NOT squared expected grade), so
  symmetric probability mass on incorrect extreme grades never cancels to zero.
- Applies per-sample class weight ``w_y`` once using the same weighted-mean
  reduction as ``torch.nn.CrossEntropyLoss(weight=w, reduction="mean")``:
      ord_loss = sum(w_y * per_sample_ord) / sum(w_y)
  (plain mean when ``weight is None``).
- When ``ordinal_weight == 0.0``, reduces identically to
  ``torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)``.
- Computes softmax probabilities and squared distances in ``float32`` for
  numerical stability under CUDA automatic mixed precision (AMP).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalHybridCrossEntropyLoss(nn.Module):
    """Weighted label-smoothed Cross-Entropy + weighted expected squared ordinal distance."""

    def __init__(
        self,
        *,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        ordinal_weight: float = 0.0,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        if ordinal_weight < 0.0:
            raise ValueError(f"ordinal_weight must be >= 0.0, got {ordinal_weight}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.label_smoothing = float(label_smoothing)
        self.ordinal_weight = float(ordinal_weight)
        self.num_classes = int(num_classes)

        if weight is not None:
            self.register_buffer("class_weight", weight.detach().clone().to(dtype=torch.float32))
        else:
            self.class_weight: torch.Tensor | None = None

        grades = torch.arange(self.num_classes, dtype=torch.float32)
        self.register_buffer("grade_indices", grades)

    def forward_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(total_loss, ce_loss, ord_loss)`` as scalar tensors."""
        weight_buf = self.class_weight
        if weight_buf is not None and weight_buf.device != logits.device:
            weight_buf = weight_buf.to(device=logits.device)

        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=weight_buf,
            label_smoothing=self.label_smoothing,
            reduction="mean",
        )

        if self.ordinal_weight == 0.0:
            zero_ord = torch.zeros_like(ce_loss)
            return ce_loss, ce_loss, zero_ord

        # Compute ordinal term in float32 for AMP stability.
        probs = torch.softmax(logits.float(), dim=-1)
        grades = self.grade_indices.to(device=logits.device, dtype=torch.float32)
        denom = float(self.num_classes - 1)
        target_f = targets.to(dtype=torch.float32).unsqueeze(1)
        sq_dist = torch.square((grades.unsqueeze(0) - target_f) / denom)
        per_sample_ord = torch.sum(probs * sq_dist, dim=-1)

        if weight_buf is not None:
            sample_weights = weight_buf[targets].to(dtype=torch.float32)
            ord_loss = torch.sum(sample_weights * per_sample_ord) / torch.sum(sample_weights).clamp_min(1e-12)
        else:
            ord_loss = torch.mean(per_sample_ord)

        total_loss = ce_loss + self.ordinal_weight * ord_loss.to(dtype=ce_loss.dtype)
        return total_loss, ce_loss, ord_loss.to(dtype=ce_loss.dtype)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the scalar hybrid loss."""
        total_loss, _, _ = self.forward_components(logits, targets)
        return total_loss
