"""Unit tests for Phase 11.5 Experiment E2 ordinal-aware hybrid loss and config."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from ml.training.losses import OrdinalHybridCrossEntropyLoss
from ml.training.trainer import load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sharp_logits_for_class(cls_idx: int, num_classes: int = 5) -> torch.Tensor:
    logits = torch.full((1, num_classes), -50.0, dtype=torch.float32)
    logits[0, cls_idx] = 50.0
    return logits


def test_correct_prediction_produces_zero_ordinal_penalty() -> None:
    loss_fn = OrdinalHybridCrossEntropyLoss(ordinal_weight=1.0, num_classes=5)
    for y in range(5):
        logits = _sharp_logits_for_class(y)
        targets = torch.tensor([y], dtype=torch.long)
        _, _, ord_loss = loss_fn.forward_components(logits, targets)
        assert torch.isfinite(ord_loss)
        assert pytest.approx(float(ord_loss.item()), abs=1e-6) == 0.0


def test_three_grade_error_is_nine_times_one_grade_error() -> None:
    loss_fn = OrdinalHybridCrossEntropyLoss(ordinal_weight=1.0, num_classes=5)
    # True grade = 4 (PDR): pred=3 is 1-grade error; pred=1 is 3-grade error.
    target = torch.tensor([4], dtype=torch.long)
    _, _, ord_err_1 = loss_fn.forward_components(_sharp_logits_for_class(3), target)
    _, _, ord_err_3 = loss_fn.forward_components(_sharp_logits_for_class(1), target)
    assert pytest.approx(float(ord_err_1.item()), abs=1e-6) == (1.0 / 4.0) ** 2
    assert pytest.approx(float(ord_err_3.item()), abs=1e-6) == (3.0 / 4.0) ** 2
    assert pytest.approx(float(ord_err_3.item()) / float(ord_err_1.item()), rel=1e-5) == 9.0


def test_symmetric_incorrect_extremes_do_not_cancel_to_zero() -> None:
    """p = [0.5, 0, 0, 0, 0.5] for y = 2 must incur ((2/4)^2) = 0.25, NOT 0.0."""
    loss_fn = OrdinalHybridCrossEntropyLoss(ordinal_weight=1.0, num_classes=5)
    logits = torch.tensor([[50.0, -50.0, -50.0, -50.0, 50.0]], dtype=torch.float32)
    target = torch.tensor([2], dtype=torch.long)
    _, _, ord_loss = loss_fn.forward_components(logits, target)
    assert float(ord_loss.item()) > 0.20
    assert pytest.approx(float(ord_loss.item()), abs=1e-5) == 0.25


def test_loss_shapes_finite_values_and_finite_gradients() -> None:
    weights = torch.tensor([0.496087, 1.06698, 0.665313, 1.519912, 1.251708], dtype=torch.float32)
    loss_fn = OrdinalHybridCrossEntropyLoss(
        weight=weights,
        label_smoothing=0.05,
        ordinal_weight=1.0,
        num_classes=5,
    )
    logits = torch.randn(16, 5, requires_grad=True)
    targets = torch.randint(0, 5, (16,))
    total, ce, ord_loss = loss_fn.forward_components(logits, targets)

    assert total.ndim == 0 and ce.ndim == 0 and ord_loss.ndim == 0
    assert torch.isfinite(total) and torch.isfinite(ce) and torch.isfinite(ord_loss)
    assert pytest.approx(float(total.item()), rel=1e-5) == float((ce + ord_loss).item())

    total.backward()
    assert logits.grad is not None
    assert logits.grad.shape == logits.shape
    assert torch.all(torch.isfinite(logits.grad))


def test_mixed_precision_autocast_compatibility() -> None:
    weights = torch.tensor([0.496087, 1.06698, 0.665313, 1.519912, 1.251708], dtype=torch.float32)
    loss_fn = OrdinalHybridCrossEntropyLoss(
        weight=weights,
        label_smoothing=0.05,
        ordinal_weight=1.0,
        num_classes=5,
    )
    logits = torch.randn(8, 5, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 5, (8,))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        total, ce, ord_loss = loss_fn.forward_components(logits, targets)
    assert torch.isfinite(total) and torch.isfinite(ce) and torch.isfinite(ord_loss)
    total.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_inverse_sqrt_class_weights_weighted_mean_reduction() -> None:
    weights = torch.tensor([0.496087, 1.06698, 0.665313, 1.519912, 1.251708], dtype=torch.float32)
    loss_fn = OrdinalHybridCrossEntropyLoss(weight=weights, ordinal_weight=1.0, num_classes=5)
    # Batch of 2: sample 0 (y=0, pred=1 -> sq_dist=1/16), sample 1 (y=4, pred=1 -> sq_dist=9/16)
    logits = torch.cat([_sharp_logits_for_class(1), _sharp_logits_for_class(1)], dim=0)
    targets = torch.tensor([0, 4], dtype=torch.long)
    _, _, ord_loss = loss_fn.forward_components(logits, targets)
    expected = (weights[0] * (1.0 / 16.0) + weights[4] * (9.0 / 16.0)) / (weights[0] + weights[4])
    assert pytest.approx(float(ord_loss.item()), rel=1e-5) == float(expected.item())


def test_disabled_ordinal_loss_matches_cross_entropy_exactly() -> None:
    weights = torch.tensor([0.496087, 1.06698, 0.665313, 1.519912, 1.251708], dtype=torch.float32)
    hybrid = OrdinalHybridCrossEntropyLoss(
        weight=weights,
        label_smoothing=0.05,
        ordinal_weight=0.0,
        num_classes=5,
    )
    ref_ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    torch.manual_seed(42)
    logits = torch.randn(32, 5)
    targets = torch.randint(0, 5, (32,))

    total, ce, ord_loss = hybrid.forward_components(logits, targets)
    expected = ref_ce(logits, targets)
    assert torch.allclose(total, expected, atol=1e-7)
    assert torch.allclose(ce, expected, atol=1e-7)
    assert float(ord_loss.item()) == 0.0


def test_e2_config_preserves_e1_and_enables_ordinal_loss() -> None:
    m1, t1, a1, p1 = load_training_config(REPO_ROOT / "configs" / "model_training_e1.yaml")
    m2, t2, a2, p2 = load_training_config(REPO_ROOT / "configs" / "model_training_e2.yaml")

    assert m1 == m2
    assert a1 == a2
    assert p1 == p2
    assert t1.ordinal_loss_weight == 0.0
    assert t2.ordinal_loss_weight == 1.0
    assert t2.checkpoint_dir == "artifacts/experiments/e2"
    assert t2.class_weight_mode == "inverse_sqrt"
    assert pytest.approx(t2.label_smoothing, abs=1e-6) == 0.05
    assert t2.selection_metric == "macro_f1"
