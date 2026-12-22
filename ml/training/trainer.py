"""Phase 3: Reproducible EfficientNet-B0 training, checkpointing, and validation loop.

Design guarantees:
- Trains strictly on the Phase 1 ``train`` split and selects checkpoints strictly
  on the ``val`` split (never touches the internal ``test`` split or external sets).
- Handles APTOS class imbalance via train-only balanced inverse-frequency weights
  in ``CrossEntropyLoss``.
- Selects the best model using ``macro_f1`` (or ``balanced_accuracy`` / ``qwk``),
  never accuracy alone.
- Supports GPU mixed precision (AMP), cosine LR scheduling, gradient clipping,
  early stopping, full history/metadata export, and seamless checkpoint resume
  to recover cleanly from Colab runtime disconnects.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from ml.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)
from ml.preprocessing.fundus import PreprocessingConfig, load_preprocessing_config
from ml.preprocessing.isolation import compute_train_class_weights
from ml.training.cache import build_preprocessed_cache
from ml.training.losses import OrdinalHybridCrossEntropyLoss
from ml.training.dataset import (
    create_dataloaders,
    load_manifest_rows,
    resolve_manifest_paths,
    validate_manifest_isolation,
)
from ml.training.model import (
    ModelConfig,
    RetinaGuardEfficientNet,
    build_model,
    load_model_config,
    save_model_checkpoint,
)
from ml.training.transforms import (
    AugmentationConfig,
    build_eval_transform,
    build_train_transform,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and runtime settings for Phase 3 training."""

    seed: int = 42
    epochs: int = 15
    batch_size: int = 32
    num_workers: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    min_lr: float = 1e-6
    mixed_precision: bool = True
    use_class_weights: bool = True
    class_weight_mode: str = "inverse"
    label_smoothing: float = 0.0
    ordinal_loss_weight: float = 0.0
    early_stopping_patience: int = 4
    selection_metric: str = "macro_f1"
    grad_clip_norm: float = 1.0
    checkpoint_dir: str = "artifacts/checkpoints/efficientnet_b0"
    preprocessed_cache_dir: str | None = None


def load_training_config(
    config_path: str | Path = "configs/model_training.yaml",
) -> tuple[ModelConfig, TrainingConfig, AugmentationConfig, PreprocessingConfig]:
    """Load model, training, augmentation, and preprocessing configs together."""
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model_cfg = load_model_config(path)

    tr = data.get("training", {})
    train_cfg = TrainingConfig(
        seed=int(tr.get("seed", 42)),
        epochs=int(tr.get("epochs", 15)),
        batch_size=int(tr.get("batch_size", 32)),
        num_workers=int(tr.get("num_workers", 2)),
        learning_rate=float(tr.get("learning_rate", 3e-4)),
        weight_decay=float(tr.get("weight_decay", 1e-4)),
        min_lr=float(tr.get("min_lr", 1e-6)),
        mixed_precision=bool(tr.get("mixed_precision", True)),
        use_class_weights=bool(tr.get("use_class_weights", True)),
        class_weight_mode=str(tr.get("class_weight_mode", "inverse")),
        label_smoothing=float(tr.get("label_smoothing", 0.0)),
        ordinal_loss_weight=float(tr.get("ordinal_loss_weight", 0.0)),
        early_stopping_patience=int(tr.get("early_stopping_patience", 4)),
        selection_metric=str(tr.get("selection_metric", "macro_f1")),
        grad_clip_norm=float(tr.get("grad_clip_norm", 1.0)),
        checkpoint_dir=str(tr.get("checkpoint_dir", "artifacts/checkpoints/efficientnet_b0")),
        preprocessed_cache_dir=(
            str(tr["preprocessed_cache_dir"]) if tr.get("preprocessed_cache_dir") else None
        ),
    )

    aug = data.get("augmentation", {})
    gamma_raw = aug.get("gamma_range")
    gain_raw = aug.get("channel_gain_range")
    aug_cfg = AugmentationConfig(
        horizontal_flip_prob=float(aug.get("horizontal_flip_prob", 0.5)),
        vertical_flip_prob=float(aug.get("vertical_flip_prob", 0.5)),
        rotation_degrees=float(aug.get("rotation_degrees", 15.0)),
        brightness_jitter=float(aug.get("brightness_jitter", 0.10)),
        contrast_jitter=float(aug.get("contrast_jitter", 0.10)),
        saturation_jitter=float(aug.get("saturation_jitter", 0.0)),
        hue_jitter=float(aug.get("hue_jitter", 0.0)),
        gamma_range=(float(gamma_raw[0]), float(gamma_raw[1])) if gamma_raw else None,
        gamma_prob=float(aug.get("gamma_prob", 0.0)),
        channel_gain_range=(float(gain_raw[0]), float(gain_raw[1])) if gain_raw else None,
        white_balance_prob=float(aug.get("white_balance_prob", 0.0)),
    )

    prep_path = data.get("preprocessing", {}).get("config_path", "configs/preprocessing.yaml")
    prep_cfg = (
        load_preprocessing_config(prep_path)
        if Path(prep_path).is_file()
        else PreprocessingConfig(target_size=model_cfg.image_size)
    )
    if prep_cfg.target_size != model_cfg.image_size:
        prep_cfg = replace(prep_cfg, target_size=model_cfg.image_size)
    return model_cfg, train_cfg, aug_cfg, prep_cfg


def verify_checkpoint_compatibility(
    checkpoint_path: str | Path,
    model_config: ModelConfig,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify an existing checkpoint can be loaded cleanly and matches ``model_config``.

    Prevents silent restarts or accidental overwriting of valid checkpoints.
    Raises ``RuntimeError`` with actionable details if the checkpoint is corrupt
    or architecturally incompatible (e.g., different backbone, num_classes, or image_size).
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Existing checkpoint {path} could not be loaded ({type(exc).__name__}: {exc}). "
            "Refusing to overwrite or silently start fresh; inspect or move the corrupt file first."
        ) from exc

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise RuntimeError(
            f"Existing checkpoint {path} is missing 'model_state_dict'. "
            "Refusing to overwrite or silently start fresh."
        )

    saved_cfg = payload.get("model_config", {})
    mismatches: list[str] = []
    for field in ("architecture", "num_classes", "image_size"):
        if field in saved_cfg and saved_cfg[field] != getattr(model_config, field):
            mismatches.append(
                f"{field}: checkpoint={saved_cfg[field]} vs current={getattr(model_config, field)}"
            )
    if mismatches:
        raise RuntimeError(
            f"Checkpoint {path} is incompatible with current ModelConfig ({'; '.join(mismatches)}). "
            "Use a matching config or a separate output_dir to preserve existing checkpoints."
        )

    extra = payload.get("extra_metadata", {})
    return {
        "checkpoint_path": str(path),
        "compatible": True,
        "epoch": int(payload.get("epoch", 0)),
        "best_epoch": int(extra.get("best_epoch", payload.get("epoch", 0))),
        "best_score": extra.get("best_score"),
        "has_optimizer_state": "optimizer_state_dict" in payload,
        "has_scheduler_state": "scheduler_state_dict" in payload,
        "has_scaler_state": isinstance(extra.get("scaler_state_dict"), dict),
    }


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_runtime_metadata(device: torch.device) -> dict[str, Any]:
    """Record hardware, PyTorch, Git revision, and platform details for reproducibility."""
    git_sha: str | None = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = None

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    return meta


def _run_validation_epoch(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate validation loss (total, CE, ordinal) and full multi-class metrics."""
    model.eval()
    total_loss = 0.0
    total_ce_loss = 0.0
    total_ord_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    correct_flags: list[float] = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            logits = model(images)
            if isinstance(criterion, OrdinalHybridCrossEntropyLoss):
                loss, ce_loss, ord_loss = criterion.forward_components(logits, labels)
            else:
                loss = criterion(logits, labels)
                ce_loss = loss
                ord_loss = torch.zeros_like(loss)

            batch_n = int(labels.size(0))
            total_loss += float(loss.item()) * batch_n
            total_ce_loss += float(ce_loss.item()) * batch_n
            total_ord_loss += float(ord_loss.item()) * batch_n
            total_samples += batch_n
            probs = torch.softmax(logits, dim=-1)
            confs, preds = torch.max(probs, dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            confidences.extend(confs.cpu().tolist())
            correct_flags.extend((preds == labels).float().cpu().tolist())

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=5)
    denom = max(1, total_samples)
    metrics["val_loss"] = round(total_loss / denom, 4)
    metrics["val_ce_loss"] = round(total_ce_loss / denom, 4)
    metrics["val_ord_loss"] = round(total_ord_loss / denom, 4)
    metrics["pdr_under_calls_ge2"] = int(sum(1 for t, p in zip(y_true, y_pred) if t == 4 and p <= 2))
    metrics["all_errors_ge2"] = int(sum(1 for t, p in zip(y_true, y_pred) if abs(t - p) >= 2))
    if confidences:
        conf_arr = np.asarray(confidences, dtype=np.float64)
        corr_arr = np.asarray(correct_flags, dtype=np.float64)
        bin_edges = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (conf_arr > lo) & (conf_arr <= hi) if lo > 0 else (conf_arr >= lo) & (conf_arr <= hi)
            if np.any(mask):
                ece += (float(np.sum(mask)) / len(conf_arr)) * abs(
                    float(np.mean(corr_arr[mask])) - float(np.mean(conf_arr[mask]))
                )
        metrics["mean_confidence"] = round(float(np.mean(conf_arr)), 4)
        metrics["ece_10_bin"] = round(float(ece), 4)
    return metrics


def train_efficientnet(
    *,
    source_path: str | Path,
    manifest_dir: str | Path,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    augmentation_config: AugmentationConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    device: str | torch.device | None = None,
    preprocessed_cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train EfficientNet-B0 on Phase 1 ``train`` split and checkpoint best on ``val``."""
    set_global_seed(training_config.seed)
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(training_config.mixed_precision and resolved_device.type == "cuda")

    out_dir = Path(output_dir or training_config.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = preprocessing_config or PreprocessingConfig(target_size=model_config.image_size)

    # Enforce Phase 1 cross-split ID & duplicate-group isolation before loading any images.
    isolation_summary = validate_manifest_isolation(manifest_dir)

    # Optional deterministic 224x224 preprocessing cache (strictly per-image, zero leakage).
    active_cache_dir = preprocessed_cache_dir or training_config.preprocessed_cache_dir
    cache_meta: dict[str, Any] | None = None
    loader_source: str | Path = source_path
    use_cached_inputs = False
    if active_cache_dir is not None:
        cache_meta = build_preprocessed_cache(
            source_path=source_path,
            manifest_dir=manifest_dir,
            cache_dir=active_cache_dir,
            preprocessing_config=prep_cfg,
            splits=("train", "val"),
            verbose=verbose,
        )
        loader_source = Path(active_cache_dir)
        use_cached_inputs = True

    train_tf = build_train_transform(
        preprocessing_config=prep_cfg,
        normalization_mean=model_config.normalization_mean,
        normalization_std=model_config.normalization_std,
        augmentation_config=augmentation_config,
        skip_opencv_preprocessing=use_cached_inputs,
    )
    eval_tf = build_eval_transform(
        preprocessing_config=prep_cfg,
        normalization_mean=model_config.normalization_mean,
        normalization_std=model_config.normalization_std,
        skip_opencv_preprocessing=use_cached_inputs,
    )

    loaders = create_dataloaders(
        manifest_dir=manifest_dir,
        source_path=loader_source,
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=training_config.batch_size,
        num_workers=training_config.num_workers,
        pin_memory=(resolved_device.type == "cuda"),
        seed=training_config.seed,
        include_test=False,  # Internal test split must remain strictly untouched during training.
        verify_isolation=False,  # Already verified above.
    )

    # Compute class weights strictly from the Phase 1 training manifest only.
    manifest_paths = resolve_manifest_paths(manifest_dir)
    train_rows = load_manifest_rows(manifest_paths["train"])
    for r in train_rows:
        declared = r.get("split", "")
        if declared and declared != "train":
            raise ValueError(
                f"Non-train row '{r['id_code']}' (split='{declared}') found in training manifest."
            )
        r["split"] = "train"

    class_weights_dict: dict[int, float] | None = None
    weight_tensor: torch.Tensor | None = None
    if training_config.use_class_weights:
        class_weights_dict = compute_train_class_weights(
            train_rows,
            num_classes=model_config.num_classes,
            strict_train_only=True,
            mode=training_config.class_weight_mode,
        )
        weight_tensor = torch.tensor(
            [class_weights_dict[c] for c in range(model_config.num_classes)],
            dtype=torch.float32,
            device=resolved_device,
        )

    criterion = OrdinalHybridCrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=float(training_config.label_smoothing),
        ordinal_weight=float(training_config.ordinal_loss_weight),
        num_classes=model_config.num_classes,
    )
    model: RetinaGuardEfficientNet = build_model(model_config).to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, training_config.epochs),
        eta_min=training_config.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    epochs_without_improvement = 0

    best_ckpt_path = out_dir / "best_checkpoint.pt"
    last_ckpt_path = out_dir / "last_checkpoint.pt"

    # Never silently overwrite an existing best_checkpoint.pt or last_checkpoint.pt
    # without verifying loadability & architectural compatibility first.
    if resume_from is not None and Path(resume_from).is_file():
        verify_checkpoint_compatibility(resume_from, model_config, map_location=resolved_device)
        ckpt = torch.load(resume_from, map_location=resolved_device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        prev_meta = ckpt.get("extra_metadata", {})
        if use_amp and isinstance(prev_meta.get("scaler_state_dict"), dict):
            scaler.load_state_dict(prev_meta["scaler_state_dict"])
        best_score = float(prev_meta.get("best_score", -1.0))
        best_epoch = int(prev_meta.get("best_epoch", 0))
        best_val_metrics = dict(prev_meta.get("best_val_metrics", {}))
        if not best_val_metrics and best_ckpt_path.is_file():
            verify_checkpoint_compatibility(best_ckpt_path, model_config, map_location=resolved_device)
            best_payload = torch.load(best_ckpt_path, map_location=resolved_device, weights_only=False)
            best_val_metrics = dict(best_payload.get("metrics", {}))
            if best_score < 0 and best_val_metrics:
                best_score = float(best_val_metrics.get(training_config.selection_metric, -1.0))
        epochs_without_improvement = int(prev_meta.get("epochs_without_improvement", 0))
        history = list(prev_meta.get("history", []))
        if verbose:
            print(
                f"[train] Resuming from {resume_from} at epoch {start_epoch}/{training_config.epochs} "
                f"(best_epoch={best_epoch}, best_{training_config.selection_metric}={best_score:.4f}, "
                f"no_improve={epochs_without_improvement}/{training_config.early_stopping_patience})",
                flush=True,
            )
    elif best_ckpt_path.is_file() or last_ckpt_path.is_file():
        raise RuntimeError(
            f"Existing checkpoint(s) found in {out_dir} (best={best_ckpt_path.is_file()}, "
            f"last={last_ckpt_path.is_file()}) but resume_from was not provided. "
            "Pass resume_from=last_checkpoint.pt to resume safely, or choose a new output_dir "
            "to avoid overwriting existing checkpoints."
        )

    selection_key = training_config.selection_metric
    early_stopped = False
    t_start = time.time()

    if verbose:
        print(
            f"[train] EfficientNet-B0 | device={resolved_device} | amp={use_amp} | "
            f"batch_size={training_config.batch_size} | epochs={start_epoch}..{training_config.epochs} | "
            f"cached_224={use_cached_inputs} | output_dir={out_dir}",
            flush=True,
        )

    for epoch in range(start_epoch, training_config.epochs + 1):
        epoch_t0 = time.time()
        model.train()
        running_loss = 0.0
        running_ce_loss = 0.0
        running_ord_loss = 0.0
        seen = 0

        for batch in loaders["train"]:
            images = batch["image"].to(resolved_device, non_blocking=True)
            labels = batch["label"].to(resolved_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss, ce_loss, ord_loss = criterion.forward_components(logits, labels)

            scaler.scale(loss).backward()
            if training_config.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_n = int(labels.size(0))
            running_loss += float(loss.item()) * batch_n
            running_ce_loss += float(ce_loss.item()) * batch_n
            running_ord_loss += float(ord_loss.item()) * batch_n
            seen += batch_n

        scheduler.step()
        train_loss = round(running_loss / max(1, seen), 4)
        train_ce_loss = round(running_ce_loss / max(1, seen), 4)
        train_ord_loss = round(running_ord_loss / max(1, seen), 4)
        val_metrics = _run_validation_epoch(model, loaders["val"], criterion, resolved_device)
        current_score = float(val_metrics.get(selection_key, val_metrics["macro_f1"]))
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_sec = round(time.time() - epoch_t0, 2)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ce_loss": train_ce_loss,
            "train_ord_loss": train_ord_loss,
            "val_loss": val_metrics["val_loss"],
            "val_ce_loss": val_metrics["val_ce_loss"],
            "val_ord_loss": val_metrics["val_ord_loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_qwk": val_metrics["quadratic_weighted_kappa"],
            "val_pdr_under_calls_ge2": val_metrics["pdr_under_calls_ge2"],
            "val_all_errors_ge2": val_metrics["all_errors_ge2"],
            "val_per_class": val_metrics["per_class"],
            "learning_rate": current_lr,
            "duration_sec": epoch_sec,
        }
        history.append(epoch_record)

        improved = current_score > best_score
        if improved:
            best_score = current_score
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_without_improvement = 0
            save_model_checkpoint(
                model,
                best_ckpt_path,
                epoch=epoch,
                metrics=val_metrics,
                extra_metadata={
                    "selection_metric": selection_key,
                    "best_score": best_score,
                    "seed": training_config.seed,
                    "class_weights": class_weights_dict,
                    "preprocessing_config": asdict(prep_cfg),
                    "runtime": collect_runtime_metadata(resolved_device),
                },
            )
        else:
            epochs_without_improvement += 1

        # Always save resumable last checkpoint in case Colab disconnects mid-run.
        last_extra: dict[str, Any] = {
            "selection_metric": selection_key,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "seed": training_config.seed,
        }
        if use_amp:
            last_extra["scaler_state_dict"] = scaler.state_dict()
        save_model_checkpoint(
            model,
            last_ckpt_path,
            epoch=epoch,
            metrics=val_metrics,
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            extra_metadata=last_extra,
        )

        if verbose:
            best_tag = " [NEW BEST]" if improved else ""
            print(
                f"Epoch {epoch:02d}/{training_config.epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_qwk={val_metrics['quadratic_weighted_kappa']:.4f} | "
                f"lr={current_lr:.2e} | {epoch_sec:.1f}s{best_tag}",
                flush=True,
            )

        if epochs_without_improvement >= training_config.early_stopping_patience:
            early_stopped = True
            if verbose:
                print(
                    f"[train] Early stopping triggered at epoch {epoch} "
                    f"(patience={training_config.early_stopping_patience}, best_epoch={best_epoch}).",
                    flush=True,
                )
            break

    total_duration_sec = round(time.time() - t_start, 2)
    runtime_meta = collect_runtime_metadata(resolved_device)

    history_path = out_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    val_report_path = out_dir / "validation_report.json"
    val_report_payload = {
        "best_epoch": best_epoch,
        "selection_metric": selection_key,
        "best_selection_score": round(best_score, 4),
        "total_duration_sec": total_duration_sec,
        "train_class_weights": class_weights_dict,
        "runtime": runtime_meta,
        "best_validation_metrics": best_val_metrics,
    }
    val_report_path.write_text(json.dumps(val_report_payload, indent=2), encoding="utf-8")

    cm_path = out_dir / "validation_confusion_matrix.png"
    if best_val_metrics.get("confusion_matrix"):
        plot_confusion_matrix(
            best_val_metrics["confusion_matrix"],
            cm_path,
            title=f"Validation Confusion Matrix (Best Epoch {best_epoch})",
        )

    curves_path = out_dir / "training_curves.png"
    if history:
        plot_training_curves(history, curves_path)

    config_snapshot_path = out_dir / "training_config_snapshot.yaml"
    config_snapshot_payload = {
        "model": asdict(model_config),
        "training": asdict(training_config),
        "augmentation": asdict(augmentation_config or AugmentationConfig()),
        "preprocessing": asdict(prep_cfg),
    }
    config_snapshot_path.write_text(
        yaml.safe_dump(config_snapshot_payload, sort_keys=False),
        encoding="utf-8",
    )

    experiment_meta_path = out_dir / "experiment_metadata.json"
    experiment_meta_payload = {
        "seed": training_config.seed,
        "mixed_precision_enabled": use_amp,
        "early_stopped": early_stopped,
        "epochs_requested": training_config.epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "selection_metric": selection_key,
        "best_selection_score": round(best_score, 4),
        "total_duration_sec": total_duration_sec,
        "manifest_isolation": isolation_summary,
        "preprocessed_cache": cache_meta,
        "train_class_weights": class_weights_dict,
        "runtime": runtime_meta,
        "config": config_snapshot_payload,
        "artifacts": {
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "training_history": str(history_path),
            "validation_report": str(val_report_path),
            "validation_confusion_matrix": str(cm_path),
            "training_curves": str(curves_path),
            "config_snapshot": str(config_snapshot_path),
        },
    }
    experiment_meta_path.write_text(
        json.dumps(experiment_meta_payload, indent=2),
        encoding="utf-8",
    )

    return {
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "training_history": str(history_path),
        "validation_report": str(val_report_path),
        "validation_confusion_matrix": str(cm_path),
        "training_curves": str(curves_path),
        "config_snapshot": str(config_snapshot_path),
        "experiment_metadata": str(experiment_meta_path),
        "best_epoch": best_epoch,
        "best_score": round(best_score, 4),
        "selection_metric": selection_key,
        "early_stopped": early_stopped,
        "epochs_completed": len(history),
        "total_duration_sec": total_duration_sec,
        "best_validation_metrics": best_val_metrics,
        "manifest_isolation": isolation_summary,
        "runtime": runtime_meta,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RetinaGuard EfficientNet-B0 on Phase 1 splits.")
    parser.add_argument("--source", required=True, help="APTOS .zip archive or extracted directory.")
    parser.add_argument("--manifest-dir", required=True, help="Directory with train/val/test CSVs.")
    parser.add_argument("--config", default="configs/model_training.yaml", help="Training YAML config.")
    parser.add_argument("--output-dir", default=None, help="Optional checkpoint output directory.")
    parser.add_argument("--resume-from", default=None, help="Optional last_checkpoint.pt to resume.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    model_cfg, train_cfg, aug_cfg, prep_cfg = load_training_config(args.config)
    if args.epochs is not None:
        train_cfg = TrainingConfig(**{**asdict(train_cfg), "epochs": args.epochs})
    summary = train_efficientnet(
        source_path=args.source,
        manifest_dir=args.manifest_dir,
        model_config=model_cfg,
        training_config=train_cfg,
        augmentation_config=aug_cfg,
        preprocessing_config=prep_cfg,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "best_validation_metrics"}, indent=2))


if __name__ == "__main__":
    main()
