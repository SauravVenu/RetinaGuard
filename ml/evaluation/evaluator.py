"""Phase 4: Internal APTOS held-out test set evaluation pipeline.

Evaluates a frozen trained checkpoint strictly once on the untouched internal
APTOS test split derived from ``train.csv`` and saves detailed metrics,
per-class reports, confusion matrix PNG, and high-confidence failure cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.evaluation.metrics import compute_classification_metrics, plot_confusion_matrix
from ml.preprocessing.fundus import PreprocessingConfig, load_preprocessing_config
from ml.training.dataset import (
    FundusManifestDataset,
    load_manifest_rows,
    resolve_manifest_paths,
    validate_manifest_isolation,
)
from ml.training.model import DR_GRADE_NAMES, load_model_checkpoint
from ml.training.transforms import build_eval_transform


def evaluate_model_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Run deterministic inference on a DataLoader and compute full metrics + failure cases."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    id_codes: list[str] = []
    all_probs: list[list[float]] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"]
            logits = model(images)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)

            for i in range(len(labels)):
                t = int(labels[i].item())
                p = int(preds[i])
                y_true.append(t)
                y_pred.append(p)
                confidences.append(float(probs[i, p]))
                id_codes.append(str(batch["id_code"][i]))
                all_probs.append([round(float(v), 5) for v in probs[i]])

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=5)

    # Identify highest-confidence misclassifications for honest error analysis.
    failures = [
        {
            "id_code": img_id,
            "true_grade": t,
            "true_label": DR_GRADE_NAMES[t],
            "pred_grade": p,
            "pred_label": DR_GRADE_NAMES[p],
            "confidence": round(conf, 4),
            "probabilities": probs,
        }
        for img_id, t, p, conf, probs in zip(id_codes, y_true, y_pred, confidences, all_probs)
        if t != p
    ]
    failures.sort(key=lambda item: -item["confidence"])

    correct_examples = [
        {
            "id_code": img_id,
            "true_grade": t,
            "pred_grade": p,
            "confidence": round(conf, 4),
        }
        for img_id, t, p, conf in zip(id_codes, y_true, y_pred, confidences)
        if t == p
    ]
    correct_examples.sort(key=lambda item: -item["confidence"])

    metrics["misclassified_count"] = len(failures)
    metrics["top_failure_cases"] = failures[:25]
    metrics["top_correct_cases"] = correct_examples[:15]
    return metrics


def evaluate_internal_test(
    *,
    checkpoint_path: str | Path,
    manifest_dir: str | Path,
    source_path: str | Path,
    output_dir: str | Path = "artifacts/evaluation/internal_aptos_test",
    preprocessing_config_path: str | Path = "configs/preprocessing.yaml",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint on the untouched APTOS internal test split."""
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, payload = load_model_checkpoint(checkpoint_path, map_location=resolved_device)

    saved_prep = payload.get("extra_metadata", {}).get("preprocessing_config")
    if isinstance(saved_prep, dict):
        prep_cfg = PreprocessingConfig(**saved_prep)
    elif Path(preprocessing_config_path).is_file():
        prep_cfg = load_preprocessing_config(preprocessing_config_path)
    else:
        prep_cfg = PreprocessingConfig(target_size=model.config.image_size)

    eval_tf = build_eval_transform(
        preprocessing_config=prep_cfg,
        normalization_mean=model.config.normalization_mean,
        normalization_std=model.config.normalization_std,
    )

    # Preserve Phase 1 split-isolation guarantees before scoring the held-out test split.
    validate_manifest_isolation(manifest_dir)
    manifest_paths = resolve_manifest_paths(manifest_dir)
    test_rows = load_manifest_rows(manifest_paths["test"])
    test_ds = FundusManifestDataset(test_rows, source_path=source_path, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    metrics = evaluate_model_on_loader(model, test_loader, resolved_device)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "internal_test_report.json"
    cm_path = out_dir / "internal_test_confusion_matrix.png"

    report = {
        "dataset": "APTOS 2019 (Internal Held-Out Test Split from train.csv)",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": payload.get("epoch"),
        "manifest_used": str(manifest_paths["test"]),
        "metrics": metrics,
        "artifacts": {
            "report_json": str(report_path),
            "confusion_matrix_png": str(cm_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        cm_path,
        title="APTOS 2019 Internal Held-Out Test Confusion Matrix",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen checkpoint on APTOS internal test split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", default="artifacts/evaluation/internal_aptos_test")
    args = parser.parse_args()
    report = evaluate_internal_test(
        checkpoint_path=args.checkpoint,
        manifest_dir=args.manifest_dir,
        source_path=args.source,
        output_dir=args.output_dir,
    )
    print(report["metrics"]["classification_report_text"])


if __name__ == "__main__":
    main()
