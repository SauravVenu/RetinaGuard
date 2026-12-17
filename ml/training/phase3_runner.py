"""Phase 3: Strictly gated real APTOS 2019 EfficientNet-B0 training preflight & runner.

Guarantees:
1. Never starts real APTOS training until the strict Phase 1 validator passes and
   the exact validated Phase 1 manifests exist with zero leakage.
2. Never silently generates or substitutes split manifests.
3. Verifies APTOS dataset integrity (archive or directory with readable train.csv),
   CUDA GPU availability, and free disk storage before launching training.
4. Uses the approved baseline EfficientNet-B0 configuration in
   ``configs/model_training.yaml`` and automatically resumes from
   ``last_checkpoint.pt`` after Colab runtime interruptions.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import shutil
from pathlib import Path
from typing import Any

import torch

from ml.preprocessing.aptos_audit import _DatasetReader
from ml.preprocessing.colab_data import find_existing_aptos_source
from ml.preprocessing.phase1_closure import validate_phase1_artifacts
from ml.training.dataset import validate_manifest_isolation
from ml.training.trainer import (
    TrainingConfig,
    collect_runtime_metadata,
    load_training_config,
    train_efficientnet,
    verify_checkpoint_compatibility,
)

ESTIMATED_ARCHIVE_GB = 9.8
ESTIMATED_TRAINING_ARTIFACTS_GB = 0.5
MIN_FREE_GB_WITH_DATASET = 2.0
MIN_FREE_GB_WITHOUT_DATASET = 12.0


def _check_dataset_integrity(source_path: Path | None) -> dict[str, Any]:
    """Verify APTOS archive/directory exists and contains readable train.csv."""
    if source_path is None or not source_path.exists():
        return {
            "available": False,
            "source_path": str(source_path) if source_path else None,
            "readable_train_csv": False,
            "error": "APTOS 2019 dataset archive or extracted directory not found.",
        }
    try:
        with _DatasetReader(source_path) as reader:
            train_csv = reader.find_csv("train.csv")
            if train_csv is None:
                return {
                    "available": True,
                    "source_path": str(source_path),
                    "readable_train_csv": False,
                    "error": f"No train.csv found inside {source_path}.",
                }
            summary = reader.archive_summary()
            return {
                "available": True,
                "source_path": str(source_path),
                "source_type": summary.get("source_type"),
                "readable_train_csv": True,
                "train_csv_entry": train_csv,
                "total_files": summary.get("total_files"),
            }
    except Exception as exc:
        return {
            "available": True,
            "source_path": str(source_path),
            "readable_train_csv": False,
            "error": f"Failed to inspect APTOS source {source_path}: {exc}",
        }


def run_phase3_preflight(
    *,
    repo_root: str | Path = ".",
    manifest_dir: str | Path | None = None,
    source_path: str | Path | None = None,
    config_path: str | Path = "configs/model_training.yaml",
    output_dir: str | Path | None = None,
    require_gpu: bool = True,
    require_phase1_authoritative: bool = True,
) -> dict[str, Any]:
    """Run all Phase 3 real-training gates without starting training or mutating splits."""
    root = Path(repo_root)
    resolved_manifest_dir = Path(manifest_dir) if manifest_dir is not None else root / "manifests" / "splits"
    resolved_config_path = Path(config_path)
    if not resolved_config_path.is_absolute():
        resolved_config_path = root / resolved_config_path

    model_cfg, train_cfg, aug_cfg, prep_cfg = load_training_config(resolved_config_path)
    ckpt_dir = Path(output_dir) if output_dir is not None else root / train_cfg.checkpoint_dir

    blockers: list[str] = []

    # 1. Strict Phase 1 manifest & safeguard gate
    phase1_report: dict[str, Any] | None = None
    manifest_isolation: dict[str, Any] | None = None
    if require_phase1_authoritative:
        phase1_report = validate_phase1_artifacts(
            repo_root=root,
            check_authoritative_aptos=True,
            require_runtime_splits=False,
            require_visual_evidence=False,
        )
        if not phase1_report["phase1_complete"]:
            blockers.append(
                "Phase 1 strict validator did not pass "
                f"(missing={len(phase1_report['missing_files'])}, errors={len(phase1_report['errors'])})."
            )
    try:
        manifest_isolation = validate_manifest_isolation(resolved_manifest_dir)
    except (FileNotFoundError, ValueError) as exc:
        blockers.append(f"Phase 1 manifest isolation check failed: {exc}")

    # 2. APTOS dataset availability & integrity
    detected_source = (
        Path(source_path)
        if source_path is not None and str(source_path).strip()
        else find_existing_aptos_source()
    )
    dataset_check = _check_dataset_integrity(detected_source)
    if not dataset_check.get("readable_train_csv", False):
        blockers.append(str(dataset_check.get("error", "APTOS dataset unavailable.")))

    # 3. GPU & storage preflight
    cuda_available = bool(torch.cuda.is_available())
    gpu_info: dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
        gpu_info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    elif require_gpu:
        blockers.append("No CUDA GPU detected (GPU runtime required for real APTOS EfficientNet-B0 training).")

    usage_target = ckpt_dir if ckpt_dir.exists() else root
    disk = shutil.disk_usage(usage_target)
    free_gb = round(disk.free / (1024**3), 2)
    required_free_gb = (
        MIN_FREE_GB_WITH_DATASET if dataset_check.get("available") else MIN_FREE_GB_WITHOUT_DATASET
    )
    storage_sufficient = free_gb >= required_free_gb
    if not storage_sufficient:
        blockers.append(
            f"Insufficient free disk space: {free_gb} GB free < {required_free_gb} GB required."
        )

    # 4. Resumable checkpoint detection & compatibility verification
    last_ckpt = ckpt_dir / "last_checkpoint.pt"
    best_ckpt = ckpt_dir / "best_checkpoint.pt"
    resume_found = last_ckpt.is_file()
    best_found = best_ckpt.is_file()
    resume_compat: dict[str, Any] | None = None
    if resume_found:
        try:
            resume_compat = verify_checkpoint_compatibility(last_ckpt, model_cfg, map_location="cpu")
        except RuntimeError as exc:
            blockers.append(f"Existing last_checkpoint.pt failed compatibility check: {exc}")
    if best_found:
        try:
            verify_checkpoint_compatibility(best_ckpt, model_cfg, map_location="cpu")
        except RuntimeError as exc:
            blockers.append(f"Existing best_checkpoint.pt failed compatibility check: {exc}")

    ready = len(blockers) == 0
    return {
        "ready_for_real_training": ready,
        "status": "READY" if ready else "BLOCKED",
        "blockers": blockers,
        "phase1_validator": (
            {
                "status": phase1_report["status"],
                "missing_files": phase1_report["missing_files"],
                "errors": phase1_report["errors"],
            }
            if phase1_report is not None
            else None
        ),
        "manifest_isolation": manifest_isolation,
        "dataset_integrity": dataset_check,
        "gpu": gpu_info,
        "storage": {
            "free_gb": free_gb,
            "recommended_min_free_gb": required_free_gb,
            "estimated_aptos_archive_gb": ESTIMATED_ARCHIVE_GB,
            "estimated_checkpoints_and_logs_gb": ESTIMATED_TRAINING_ARTIFACTS_GB,
            "storage_sufficient": storage_sufficient,
        },
        "resume": {
            "checkpoint_dir": str(ckpt_dir),
            "last_checkpoint_path": str(last_ckpt),
            "resume_checkpoint_found": resume_found,
            "best_checkpoint_path": str(best_ckpt),
            "best_checkpoint_found": best_found,
            "checkpoint_compatibility": resume_compat,
        },
        "baseline_experiment_config": {
            "config_path": str(resolved_config_path),
            "model": asdict(model_cfg),
            "training": asdict(train_cfg),
            "augmentation": asdict(aug_cfg),
            "preprocessing": asdict(prep_cfg),
        },
        "runtime": collect_runtime_metadata(torch.device("cuda" if cuda_available else "cpu")),
    }


def run_phase3_real_training(
    *,
    repo_root: str | Path = ".",
    manifest_dir: str | Path | None = None,
    source_path: str | Path | None = None,
    config_path: str | Path = "configs/model_training.yaml",
    output_dir: str | Path | None = None,
    require_gpu: bool = True,
    require_phase1_authoritative: bool = True,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Execute baseline EfficientNet-B0 training ONLY after all Phase 3 preflight gates pass."""
    preflight = run_phase3_preflight(
        repo_root=repo_root,
        manifest_dir=manifest_dir,
        source_path=source_path,
        config_path=config_path,
        output_dir=output_dir,
        require_gpu=require_gpu,
        require_phase1_authoritative=require_phase1_authoritative,
    )
    if not preflight["ready_for_real_training"]:
        raise RuntimeError(
            "Phase 3 real training BLOCKED by preflight checks:\n- "
            + "\n- ".join(preflight["blockers"])
        )

    root = Path(repo_root)
    resolved_config_path = Path(config_path)
    if not resolved_config_path.is_absolute():
        resolved_config_path = root / resolved_config_path
    model_cfg, train_cfg, aug_cfg, prep_cfg = load_training_config(resolved_config_path)
    if epochs_override is not None:
        train_cfg = TrainingConfig(**{**asdict(train_cfg), "epochs": int(epochs_override)})

    ckpt_dir = Path(preflight["resume"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "preflight_report.json").write_text(
        json.dumps(preflight, indent=2), encoding="utf-8"
    )

    resume_path = (
        preflight["resume"]["last_checkpoint_path"]
        if preflight["resume"]["resume_checkpoint_found"]
        else None
    )
    resolved_manifest_dir = Path(manifest_dir) if manifest_dir is not None else root / "manifests" / "splits"
    result = train_efficientnet(
        source_path=preflight["dataset_integrity"]["source_path"],
        manifest_dir=resolved_manifest_dir,
        model_config=model_cfg,
        training_config=train_cfg,
        augmentation_config=aug_cfg,
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        resume_from=resume_path,
        device="cuda" if preflight["gpu"]["cuda_available"] else "cpu",
    )
    result["preflight_report"] = str(ckpt_dir / "preflight_report.json")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RetinaGuard Phase 3 preflight validator and resumable EfficientNet-B0 runner."
    )
    parser.add_argument("--repo-root", default=".", help="Path to RetinaGuard repository root.")
    parser.add_argument("--manifest-dir", default=None, help="Override Phase 1 manifest directory.")
    parser.add_argument("--source", default=None, help="Optional explicit APTOS ZIP or directory.")
    parser.add_argument("--config", default="configs/model_training.yaml", help="Training config YAML.")
    parser.add_argument("--output-dir", default=None, help="Optional checkpoint output directory.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Start training ONLY if all Phase 3 preflight checks pass.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.run:
        res = run_phase3_real_training(
            repo_root=args.repo_root,
            manifest_dir=args.manifest_dir,
            source_path=args.source,
            config_path=args.config,
            output_dir=args.output_dir,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "best_validation_metrics"}, indent=2))
        return

    report = run_phase3_preflight(
        repo_root=args.repo_root,
        manifest_dir=args.manifest_dir,
        source_path=args.source,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
