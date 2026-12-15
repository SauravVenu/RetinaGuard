"""Phase 3 & 4 shared classification metrics (pure NumPy + Matplotlib).

Implemented in pure NumPy so metrics run identically on Google Colab Linux
and Windows workstations without native Cython DLL compatibility issues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.training.model import DR_GRADE_NAMES


def compute_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = 5,
) -> np.ndarray:
    """Compute a ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_quadratic_weighted_kappa(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = 5,
) -> float:
    """Compute Cohen's Quadratic Weighted Kappa (QWK) for ordinal DR grades 0..4."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes).astype(np.float64)
    n = float(cm.sum())
    if n == 0.0:
        return 0.0

    idx = np.arange(num_classes, dtype=np.float64)
    weights = np.square(idx[:, None] - idx[None, :]) / float((num_classes - 1) ** 2)

    hist_true = cm.sum(axis=1)
    hist_pred = cm.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / n

    obs_weighted = float(np.sum(weights * cm))
    exp_weighted = float(np.sum(weights * expected))
    if exp_weighted <= 1e-12:
        return 1.0 if obs_weighted <= 1e-12 else 0.0
    return float(1.0 - (obs_weighted / exp_weighted))


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = 5,
) -> dict[str, Any]:
    """Compute accuracy, balanced accuracy, macro/weighted F1, QWK, and per-class stats."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = int(cm.sum())
    if total == 0:
        raise ValueError("Cannot compute classification metrics on zero samples.")

    accuracy = float(np.trace(cm) / total)
    qwk = compute_quadratic_weighted_kappa(y_true, y_pred, num_classes=num_classes)

    per_class: list[dict[str, Any]] = []
    present_recalls: list[float] = []
    present_f1s: list[float] = []
    weighted_f1_sum = 0.0

    for c in range(num_classes):
        tp = int(cm[c, c])
        support = int(cm[c, :].sum())
        pred_total = int(cm[:, c].sum())
        precision = float(tp / pred_total) if pred_total > 0 else 0.0
        recall = float(tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class.append(
            {
                "grade": c,
                "label": DR_GRADE_NAMES.get(c, str(c)),
                "support": support,
                "predicted_count": pred_total,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
        if support > 0:
            present_recalls.append(recall)
            present_f1s.append(f1)
            weighted_f1_sum += f1 * support

    balanced_accuracy = float(np.mean(present_recalls)) if present_recalls else 0.0
    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0
    weighted_f1 = float(weighted_f1_sum / total)

    lines = [
        f"{'Grade':<20} {'Support':>8} {'Precision':>10} {'Recall':>10} {'F1':>10}",
        "-" * 62,
    ]
    for item in per_class:
        name = f"{item['grade']}: {item['label']}"
        lines.append(
            f"{name:<20} {item['support']:>8d} {item['precision']:>10.4f} "
            f"{item['recall']:>10.4f} {item['f1']:>10.4f}"
        )
    lines.append("-" * 62)
    lines.append(
        f"Accuracy={accuracy:.4f} | BalancedAcc={balanced_accuracy:.4f} | "
        f"MacroF1={macro_f1:.4f} | WeightedF1={weighted_f1:.4f} | QWK={qwk:.4f}"
    )

    return {
        "num_samples": total,
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "quadratic_weighted_kappa": round(qwk, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": "\n".join(lines),
    }


def plot_confusion_matrix(
    confusion_matrix: Sequence[Sequence[int]] | np.ndarray,
    output_path: str | Path,
    title: str = "RetinaGuard Confusion Matrix (ICDR DR Grades 0-4)",
) -> Path:
    """Save an annotated confusion matrix PNG figure."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    labels = [f"{g}: {DR_GRADE_NAMES.get(g, g)}" for g in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True DR Grade",
        xlabel="Predicted DR Grade",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(
    history: Sequence[dict[str, Any]],
    output_path: str | Path,
    title: str = "RetinaGuard EfficientNet-B0 Training Curves",
) -> Path:
    """Save a 2-panel training/validation loss and metric curve PNG figure."""
    if not history:
        raise ValueError("Cannot plot training curves from empty history.")

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_loss = [float(item["val_loss"]) for item in history]
    val_macro_f1 = [float(item["val_macro_f1"]) for item in history]
    val_bal_acc = [float(item["val_balanced_accuracy"]) for item in history]
    val_qwk = [float(item["val_qwk"]) for item in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=140)
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Loss per Epoch")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, val_macro_f1, marker="o", label="Val Macro-F1")
    ax2.plot(epochs, val_bal_acc, marker="s", label="Val Balanced Acc")
    ax2.plot(epochs, val_qwk, marker="^", label="Val QWK")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_title("Validation Metrics per Epoch")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
