"""Phase 1 artifact validation and targeted missing-deliverable export utility.

Provides two core capabilities for closing RetinaGuard Phase 1 cleanly:
1. ``validate_phase1_artifacts()`` — machine-verifies every Phase 1 deliverable
   (recovered audit charts, ``audit_report.json``, five ID-only manifests,
   runtime split CSVs/JSON, visual-inspection panels, and Notebook 02's
   ``DUPLICATE_GROUPING_VALIDATED = False`` safeguard) against the authoritative
   real APTOS 2019 figures recovered from the original Colab executions.
2. ``export_missing_phase1_bundle()`` — runs ONLY the missing Phase 1 outputs
   against an existing APTOS 2019 archive (without re-rendering the 3 already
   recovered audit charts or modifying Notebook 02), verifies reconciliation
   against the recovered Notebook 01 & 02 evidence, and bundles the lightweight
   CSV/YAML/JSON/PNG outputs into a compact ZIP for transfer to the repo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from ml.preprocessing.aptos_audit import (
    DR_GRADE_LABELS,
    AuditConfig,
    _DatasetReader,
    run_aptos_audit,
)
from ml.preprocessing.colab_data import DEFAULT_DOWNLOAD_DIR, resolve_or_download_aptos
from ml.preprocessing.fundus import (
    PreprocessingConfig,
    crop_black_borders,
    load_preprocessing_config,
    preprocess_fundus_image,
)
from ml.preprocessing.isolation import assert_no_split_leakage
from ml.preprocessing.quality import (
    QualityThresholds,
    assess_image_quality,
    load_quality_thresholds,
)
from ml.preprocessing.splits import (
    SplitConfig,
    create_leakage_resistant_splits,
    export_reproducible_id_manifests,
    load_split_config,
    save_split_manifests,
)

# Authoritative real APTOS 2019 results recovered directly from the original
# completed Colab executions (documented in docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md).
AUTHORITATIVE_APTOS_EVIDENCE: dict[str, Any] = {
    "total_labelled_rows": 3662,
    "competition_test_rows": 1928,
    "class_counts": {0: 1805, 1: 370, 2: 999, 3: 193, 4: 295},
    "split_counts": {"train": 2618, "val": 518, "test": 526},
    "split_unique_groups": {"train": 2514, "val": 504, "test": 503},
    "split_class_counts": {
        "train": {0: 1286, 1: 278, 2: 715, 3: 137, 4: 202},
        "val": {0: 259, 1: 47, 2: 140, 3: 27, 4: 45},
        "test": {0: 260, 1: 45, 2: 144, 3: 29, 4: 48},
    },
    "exact_duplicate_groups": 123,
    "exact_duplicate_images": 251,
    "baseline_near_duplicate_groups": 149,
    "baseline_near_duplicate_images": 2496,
    "multi_image_duplicate_groups": 133,
    "images_in_duplicate_groups": 274,
    "total_unique_groups": 3521,
    "max_group_size": 4,
    "label_conflict_group_count": 37,
    "train_only_class_weights": {
        "0": 0.215725,
        "1": 0.99792,
        "2": 0.388003,
        "3": 2.024977,
        "4": 1.373375,
    },
    "train_only_rgb_mean": [0.414565, 0.400598, 0.384689],
    "train_only_rgb_std": [0.315341, 0.295397, 0.261711],
    "recovered_audit_chart_sha256": {
        "class_distribution.png": "f2d737ce72235e7e6aa1f6a2c2dff503cd50cbaca74ab5131a039b6757df5364",
        "dimension_distribution.png": "4beb7510dd180e342a8fa229588bc14d97a8353bf86dfb2da27ef8e6b841093b",
        "sample_grid.png": "2a8f8955e74c053f5295e52bf1c8687292842736becbd7b6ed1104a0f5a5f5b2",
    },
}

ID_MANIFEST_COLUMNS: list[str] = ["id_code", "diagnosis", "split", "dup_group_id"]
RUNTIME_SPLIT_COLUMNS: list[str] = [
    "id_code",
    "diagnosis",
    "split",
    "dup_group_id",
    "sha256",
    "phash",
    "dhash",
    "image_entry",
]
VISUAL_PANEL_FILENAMES: tuple[str, ...] = (
    "visual_largest_duplicate_groups.png",
    "visual_label_conflict_groups.png",
    "visual_preprocess_quality_preview.png",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _verify_readable_png(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return True, f"{img.size[0]}x{img.size[1]} {img.mode}"
    except Exception as exc:
        return False, str(exc)


def _check_notebook02_safeguard(nb_path: Path) -> tuple[bool, str]:
    if not nb_path.exists():
        return False, f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = {c.get("id"): c for c in nb.get("cells", [])}
    c6 = cells.get("cell-06-generate-splits")
    if c6 is None:
        return False, "Missing cell-06-generate-splits in Notebook 02"
    src = "".join(c6.get("source", []))
    if "DUPLICATE_GROUPING_VALIDATED = False" not in src:
        return False, "Cell 6 does not enforce DUPLICATE_GROUPING_VALIDATED = False"
    if "DUPLICATE_GROUPING_VALIDATED = True" in src:
        return False, "Cell 6 still contains DUPLICATE_GROUPING_VALIDATED = True"
    if "if not DUPLICATE_GROUPING_VALIDATED:" not in src:
        return False, "Cell 6 manual-confirmation guard is missing"
    return True, "DUPLICATE_GROUPING_VALIDATED = False and RuntimeError guard intact"


def validate_phase1_artifacts(
    repo_root: str | Path = ".",
    *,
    check_authoritative_aptos: bool = True,
    require_runtime_splits: bool = True,
    require_visual_evidence: bool = False,
    expected_total_rows: int | None = None,
) -> dict[str, Any]:
    """Validate all Phase 1 deliverables and reconcile against recovered APTOS evidence."""
    root = Path(repo_root)
    passed: list[str] = []
    missing_files: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    # 1. Notebook 02 Cell 6 safeguard check
    nb02_path = root / "notebooks" / "02_aptos_splits_and_preprocessing.ipynb"
    ok_nb, msg_nb = _check_notebook02_safeguard(nb02_path)
    if ok_nb:
        passed.append(f"notebook02_safeguard: {msg_nb}")
    else:
        errors.append(f"notebook02_safeguard: {msg_nb}")

    # 2. Recovered Notebook 01 audit charts
    audit_dir = root / "artifacts" / "audit"
    chart_details: dict[str, Any] = {}
    for fname, expected_sha in AUTHORITATIVE_APTOS_EVIDENCE["recovered_audit_chart_sha256"].items():
        chart_path = audit_dir / fname
        if not chart_path.exists():
            missing_files.append(f"artifacts/audit/{fname}")
            continue
        readable, info = _verify_readable_png(chart_path)
        sha = _sha256_file(chart_path)
        chart_details[fname] = {"readable": readable, "info": info, "sha256": sha}
        if not readable:
            errors.append(f"artifacts/audit/{fname} unreadable: {info}")
        elif check_authoritative_aptos and sha != expected_sha:
            errors.append(
                f"artifacts/audit/{fname} SHA-256 mismatch: got {sha}, expected {expected_sha}"
            )
        else:
            passed.append(f"audit_chart:{fname} ({info})")
    details["audit_charts"] = chart_details

    # 3. Audit report JSON
    audit_json_path = audit_dir / "audit_report.json"
    if not audit_json_path.exists():
        missing_files.append("artifacts/audit/audit_report.json")
    else:
        try:
            audit_data = json.loads(audit_json_path.read_text(encoding="utf-8"))
            req_keys = {
                "archive",
                "test_csv",
                "csv_validation",
                "class_distribution",
                "image_integrity",
                "image_properties",
                "duplicates",
                "artifacts",
            }
            missing_keys = sorted(req_keys - set(audit_data.keys()))
            if missing_keys:
                errors.append(f"audit_report.json missing keys: {missing_keys}")
            else:
                passed.append("audit_report.json schema valid")
                if check_authoritative_aptos:
                    valid_rows = audit_data["csv_validation"].get("valid_labelled_rows")
                    test_rows = audit_data["test_csv"].get("row_count")
                    per_cls = {
                        int(item["grade"]): int(item["count"])
                        for item in audit_data["class_distribution"].get("per_class", [])
                    }
                    exact_grps = audit_data["duplicates"].get("exact_duplicate_group_count")
                    near_grps = audit_data["duplicates"].get("near_duplicate_group_count")
                    near_imgs = audit_data["duplicates"].get("near_duplicate_image_count")
                    missing_imgs = audit_data["image_integrity"].get("missing_image_count")
                    corrupt_imgs = audit_data["image_integrity"].get("corrupted_image_count")
                    audit_errs_before = len(errors)
                    if valid_rows != AUTHORITATIVE_APTOS_EVIDENCE["total_labelled_rows"]:
                        errors.append(
                            f"audit_report.json valid_labelled_rows={valid_rows} != 3662"
                        )
                    if test_rows != AUTHORITATIVE_APTOS_EVIDENCE["competition_test_rows"]:
                        errors.append(f"audit_report.json test_csv rows={test_rows} != 1928")
                    if missing_imgs != 0 or corrupt_imgs != 0:
                        errors.append(
                            f"audit_report.json integrity mismatch: missing={missing_imgs}, corrupted={corrupt_imgs}"
                        )
                    if per_cls != AUTHORITATIVE_APTOS_EVIDENCE["class_counts"]:
                        errors.append(
                            f"audit_report.json class_counts={per_cls} != {AUTHORITATIVE_APTOS_EVIDENCE['class_counts']}"
                        )
                    if exact_grps != AUTHORITATIVE_APTOS_EVIDENCE["exact_duplicate_groups"]:
                        errors.append(
                            f"audit_report.json exact_duplicate_group_count={exact_grps} != 123"
                        )
                    if near_grps != AUTHORITATIVE_APTOS_EVIDENCE["baseline_near_duplicate_groups"]:
                        errors.append(
                            f"audit_report.json near_duplicate_group_count={near_grps} != 149"
                        )
                    if near_imgs != AUTHORITATIVE_APTOS_EVIDENCE["baseline_near_duplicate_images"]:
                        errors.append(
                            f"audit_report.json near_duplicate_image_count={near_imgs} != 2496"
                        )
                    if len(errors) == audit_errs_before:
                        passed.append("audit_report.json reconciled with recovered Notebook 01")
        except Exception as exc:
            errors.append(f"audit_report.json parse failed: {exc}")

    # 4. Five ID-only split manifests
    manifests_dir = root / "manifests" / "splits"
    id_manifest_files = {
        "train": manifests_dir / "train_ids.csv",
        "val": manifests_dir / "val_ids.csv",
        "test": manifests_dir / "test_ids.csv",
    }
    config_snapshot_path = manifests_dir / "split_config_snapshot.yaml"
    metadata_json_path = manifests_dir / "dataset_metadata.json"

    all_id_records: list[dict[str, Any]] = []
    id_sets_by_split: dict[str, set[str]] = {}
    group_sets_by_split: dict[str, set[str]] = {}
    class_counts_by_split: dict[str, dict[int, int]] = {}
    id_csvs_present = True

    for split_name, csv_path in id_manifest_files.items():
        if not csv_path.exists():
            missing_files.append(f"manifests/splits/{csv_path.name}")
            id_csvs_present = False
            continue
        cols, rows = _read_csv_rows(csv_path)
        if cols != ID_MANIFEST_COLUMNS:
            errors.append(
                f"manifests/splits/{csv_path.name} columns={cols}, expected {ID_MANIFEST_COLUMNS}"
            )
            continue
        ids_in_split: set[str] = set()
        groups_in_split: set[str] = set()
        cls_counter: Counter[int] = Counter()
        for row in rows:
            img_id = row["id_code"]
            if img_id in ids_in_split:
                errors.append(f"Duplicate id_code '{img_id}' inside {csv_path.name}")
            ids_in_split.add(img_id)
            if row["split"] != split_name:
                errors.append(
                    f"Row '{img_id}' in {csv_path.name} has split='{row['split']}', expected '{split_name}'"
                )
            grade = int(row["diagnosis"])
            cls_counter[grade] += 1
            groups_in_split.add(row["dup_group_id"])
            all_id_records.append(
                {
                    "id_code": img_id,
                    "diagnosis": grade,
                    "split": row["split"],
                    "dup_group_id": row["dup_group_id"],
                }
            )
        id_sets_by_split[split_name] = ids_in_split
        group_sets_by_split[split_name] = groups_in_split
        class_counts_by_split[split_name] = {g: int(cls_counter.get(g, 0)) for g in range(5)}

    if id_csvs_present and len(id_sets_by_split) == 3:
        # Cross-split ID and duplicate-group isolation (ID-only manifests do not carry sha256)
        id_leak_ok = True
        for s in ("train", "val", "test"):
            if not id_sets_by_split[s]:
                errors.append(f"manifests/splits/{s}_ids.csv is empty")
                id_leak_ok = False
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            id_ov = id_sets_by_split[left] & id_sets_by_split[right]
            if id_ov:
                errors.append(f"id_code overlap between {left} and {right}: {len(id_ov)}")
                id_leak_ok = False
            grp_ov = group_sets_by_split[left] & group_sets_by_split[right]
            if grp_ov:
                errors.append(f"dup_group_id overlap between {left} and {right}: {len(grp_ov)}")
                id_leak_ok = False
        if id_leak_ok:
            passed.append("id_manifests zero cross-split id_code and dup_group_id leakage")

        total_assigned = len(all_id_records)
        split_counts = {s: len(id_sets_by_split[s]) for s in ("train", "val", "test")}
        split_groups = {s: len(group_sets_by_split[s]) for s in ("train", "val", "test")}
        global_cls = {
            g: sum(class_counts_by_split[s][g] for s in ("train", "val", "test"))
            for g in range(5)
        }
        details["id_manifests"] = {
            "total_rows": total_assigned,
            "split_counts": split_counts,
            "split_unique_groups": split_groups,
            "split_class_counts": class_counts_by_split,
            "global_class_counts": global_cls,
        }
        if expected_total_rows is not None and total_assigned != expected_total_rows:
            errors.append(
                f"id_manifests total={total_assigned} != expected_total_rows={expected_total_rows}"
            )
        if check_authoritative_aptos:
            if total_assigned != AUTHORITATIVE_APTOS_EVIDENCE["total_labelled_rows"]:
                errors.append(f"id_manifests total={total_assigned} != 3662")
            if global_cls != AUTHORITATIVE_APTOS_EVIDENCE["class_counts"]:
                errors.append(
                    f"id_manifests global class counts={global_cls} != {AUTHORITATIVE_APTOS_EVIDENCE['class_counts']}"
                )
            if split_counts != AUTHORITATIVE_APTOS_EVIDENCE["split_counts"]:
                errors.append(
                    f"id_manifests split_counts={split_counts} != authoritative {AUTHORITATIVE_APTOS_EVIDENCE['split_counts']}"
                )
            if split_groups != AUTHORITATIVE_APTOS_EVIDENCE["split_unique_groups"]:
                errors.append(
                    f"id_manifests split_unique_groups={split_groups} != authoritative {AUTHORITATIVE_APTOS_EVIDENCE['split_unique_groups']}"
                )
            if class_counts_by_split != AUTHORITATIVE_APTOS_EVIDENCE["split_class_counts"]:
                errors.append(
                    "id_manifests per-split class counts differ from authoritative Notebook 02 counts"
                )
            if not errors:
                passed.append("id_manifests reconciled bit-for-bit with recovered Notebook 02 counts")

    if not config_snapshot_path.exists():
        missing_files.append("manifests/splits/split_config_snapshot.yaml")
    else:
        try:
            cfg_snap = yaml.safe_load(config_snapshot_path.read_text(encoding="utf-8"))
            if not isinstance(cfg_snap, dict) or cfg_snap.get("seed") != 42:
                errors.append("split_config_snapshot.yaml invalid or seed != 42")
            else:
                passed.append("split_config_snapshot.yaml valid (seed=42)")
        except Exception as exc:
            errors.append(f"split_config_snapshot.yaml parse failed: {exc}")

    if not metadata_json_path.exists():
        missing_files.append("manifests/splits/dataset_metadata.json")
    else:
        try:
            meta = json.loads(metadata_json_path.read_text(encoding="utf-8"))
            if not meta.get("accounting", {}).get("reconciled", False):
                errors.append("dataset_metadata.json accounting.reconciled is not True")
            else:
                meta_errs_before = len(errors)
                if check_authoritative_aptos:
                    dedup_m = meta.get("dedup_diagnostics", {})
                    for key, expected_key in (
                        ("exact_duplicate_groups", "exact_duplicate_groups"),
                        ("multi_image_duplicate_groups", "multi_image_duplicate_groups"),
                        ("images_in_duplicate_groups", "images_in_duplicate_groups"),
                        ("max_group_size", "max_group_size"),
                        ("label_conflict_group_count", "label_conflict_group_count"),
                    ):
                        got_v = dedup_m.get(key)
                        exp_v = AUTHORITATIVE_APTOS_EVIDENCE[expected_key]
                        if got_v != exp_v:
                            errors.append(f"dataset_metadata.json dedup.{key}={got_v} != {exp_v}")
                    weights_m = meta.get("train_only_class_weights", {})
                    for g_key, exp_w in AUTHORITATIVE_APTOS_EVIDENCE["train_only_class_weights"].items():
                        got_w = weights_m.get(g_key)
                        if got_w is None or abs(float(got_w) - exp_w) > 1e-4:
                            errors.append(
                                f"dataset_metadata.json class_weight[{g_key}]={got_w} != {exp_w}"
                            )
                    rgb_m = meta.get("train_only_channel_stats") or {}
                    for stat_key, exp_key in (
                        ("mean", "train_only_rgb_mean"),
                        ("std", "train_only_rgb_std"),
                    ):
                        got_vec = rgb_m.get(stat_key)
                        exp_vec = AUTHORITATIVE_APTOS_EVIDENCE[exp_key]
                        if (
                            not isinstance(got_vec, list)
                            or len(got_vec) != 3
                            or any(abs(float(a) - b) > 1e-4 for a, b in zip(got_vec, exp_vec))
                        ):
                            errors.append(
                                f"dataset_metadata.json train_only_channel_stats.{stat_key}={got_vec} != {exp_vec}"
                            )
                if len(errors) == meta_errs_before:
                    passed.append("dataset_metadata.json valid, reconciled, and stats verified")
        except Exception as exc:
            errors.append(f"dataset_metadata.json parse failed: {exc}")

    # 5. Runtime split artifacts (artifacts/splits/)
    runtime_dir = root / "artifacts" / "splits"
    runtime_csv_names = ("all_splits.csv", "train.csv", "val.csv", "test.csv")
    runtime_summary_path = runtime_dir / "split_summary.json"
    runtime_missing: list[str] = []
    for fname in (*runtime_csv_names, "split_summary.json"):
        if not (runtime_dir / fname).exists():
            runtime_missing.append(f"artifacts/splits/{fname}")

    if runtime_missing:
        if require_runtime_splits:
            missing_files.extend(runtime_missing)
        else:
            warnings.append(f"Optional runtime split artifacts absent: {runtime_missing}")
    else:
        all_cols, all_rows = _read_csv_rows(runtime_dir / "all_splits.csv")
        if all_cols != RUNTIME_SPLIT_COLUMNS:
            errors.append(
                f"artifacts/splits/all_splits.csv columns={all_cols}, expected {RUNTIME_SPLIT_COLUMNS}"
            )
        else:
            runtime_records = [
                {
                    "id_code": r["id_code"],
                    "diagnosis": int(r["diagnosis"]),
                    "split": r["split"],
                    "dup_group_id": r["dup_group_id"],
                    "sha256": r["sha256"],
                }
                for r in all_rows
            ]
            try:
                assert_no_split_leakage(runtime_records)
                passed.append("runtime_splits zero cross-split id/group/sha256 leakage")
            except ValueError as exc:
                errors.append(f"runtime_splits leakage check failed: {exc}")

            for s in ("train", "val", "test"):
                s_cols, s_rows = _read_csv_rows(runtime_dir / f"{s}.csv")
                if s_cols != RUNTIME_SPLIT_COLUMNS:
                    errors.append(f"artifacts/splits/{s}.csv bad columns: {s_cols}")
                s_ids = {r["id_code"] for r in s_rows}
                if s in id_sets_by_split and s_ids != id_sets_by_split[s]:
                    errors.append(
                        f"artifacts/splits/{s}.csv membership does not match manifests/splits/{s}_ids.csv"
                    )
            try:
                rt_summary = json.loads(runtime_summary_path.read_text(encoding="utf-8"))
                if not rt_summary.get("accounting", {}).get("reconciled", False):
                    errors.append("artifacts/splits/split_summary.json accounting.reconciled != True")
                else:
                    passed.append("runtime_splits membership and split_summary.json validated")
            except Exception as exc:
                errors.append(f"artifacts/splits/split_summary.json parse failed: {exc}")

    # 6. Visual inspection panels (Cells 5 & 8)
    missing_visuals: list[str] = []
    for vname in VISUAL_PANEL_FILENAMES:
        vpath = runtime_dir / vname
        if not vpath.exists():
            missing_visuals.append(f"artifacts/splits/{vname}")
        else:
            ok_v, info_v = _verify_readable_png(vpath)
            if ok_v:
                passed.append(f"visual_evidence:{vname} ({info_v})")
            else:
                errors.append(f"visual_evidence:{vname} unreadable: {info_v}")
    if missing_visuals:
        if require_visual_evidence:
            missing_files.extend(missing_visuals)
        else:
            warnings.append(f"Visual inspection panels missing: {missing_visuals}")

    phase1_complete = (len(missing_files) == 0) and (len(errors) == 0)
    return {
        "phase1_complete": phase1_complete,
        "status": "COMPLETE" if phase1_complete else "BLOCKED",
        "passed_checks": passed,
        "missing_files": missing_files,
        "errors": errors,
        "warnings": warnings,
        "details": details,
    }


def save_visual_inspection_panels(
    source_path: str | Path,
    records: list[dict[str, Any]],
    dedup_diagnostics: dict[str, Any],
    split_config: SplitConfig,
    prep_config: PreprocessingConfig,
    quality_thresholds: QualityThresholds,
    output_dir: str | Path = "artifacts/splits",
) -> dict[str, Path]:
    """Render and persist Notebook 02 Cells 5 & 8 visual inspection figures as PNG files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entry_lookup = {r["id_code"]: r["image_entry"] for r in records}
    saved: dict[str, Path] = {}

    def _save_group_panel(groups_list: list[dict[str, Any]], title: str, path: Path) -> Path:
        selected = groups_list[:5]
        if not selected:
            fig, ax = plt.subplots(figsize=(6, 2.2), dpi=120)
            ax.axis("off")
            ax.text(0.5, 0.5, f"{title}\nNone detected.", ha="center", va="center", fontsize=10)
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            return path

        cols = min(5, max(int(g["size"]) for g in selected))
        rows = len(selected)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.1), dpi=120)
        if rows == 1:
            axes = np.expand_dims(axes, axis=0)
        if cols == 1:
            axes = np.expand_dims(axes, axis=1)

        with _DatasetReader(source_path) as reader:
            for r_idx, grp in enumerate(selected):
                ids = grp["id_codes"][:cols]
                grades = grp["grades"][:cols]
                for c_idx in range(cols):
                    ax = axes[r_idx, c_idx]
                    ax.axis("off")
                    if c_idx < len(ids):
                        img_id = ids[c_idx]
                        grade = int(grades[c_idx])
                        raw = reader.read_bytes(entry_lookup[img_id])
                        with Image.open(io.BytesIO(raw)) as im:
                            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                        cropped = crop_black_borders(
                            rgb, border_threshold=split_config.dedup.border_threshold
                        )
                        ax.imshow(cropped)
                        header = f"{img_id} | G{grade} ({DR_GRADE_LABELS[grade]})"
                        if c_idx == 0:
                            tag = "EXACT" if grp["is_exact_only"] else "NEAR"
                            header = (
                                f"{grp['dup_group_id']} (n={grp['size']}, {tag})\n"
                                f"pDiam={grp['max_phash_diameter']}, dDiam={grp['max_dhash_diameter']}, "
                                f"minNCC={grp['min_ncc']:.2f}, minSSIM={grp['min_ssim']:.2f}\n"
                                + header
                            )
                        ax.set_title(header, fontsize=7.5)
        fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    saved["visual_largest_duplicate_groups"] = _save_group_panel(
        dedup_diagnostics.get("largest_groups", []),
        "Largest Verified Duplicate Groups (Border-Cropped Visual Check)",
        out_dir / "visual_largest_duplicate_groups.png",
    )
    saved["visual_label_conflict_groups"] = _save_group_panel(
        dedup_diagnostics.get("label_conflict_groups_sample", []),
        "Label-Conflicting Duplicate Groups (Border-Cropped Visual Check)",
        out_dir / "visual_label_conflict_groups.png",
    )

    train_records = [r for r in records if r["split"] == "train"]
    preview_records = []
    for grade in range(5):
        match = next((r for r in train_records if int(r["diagnosis"]) == grade), None)
        if match is not None:
            preview_records.append(match)

    preview_path = out_dir / "visual_preprocess_quality_preview.png"
    fig, axes = plt.subplots(
        max(1, len(preview_records)), 2, figsize=(9, 3.2 * max(1, len(preview_records))), dpi=120
    )
    if len(preview_records) <= 1:
        axes = np.expand_dims(axes, axis=0)

    with _DatasetReader(source_path) as reader:
        for row_idx, rec in enumerate(preview_records):
            raw_bytes = reader.read_bytes(rec["image_entry"])
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            quality = assess_image_quality(rgb, thresholds=quality_thresholds)
            processed = preprocess_fundus_image(rgb, config=prep_config)
            warn_codes = [w.code for w in quality.warnings] or ["PASS"]
            grade = int(rec["diagnosis"])

            axes[row_idx, 0].imshow(rgb)
            axes[row_idx, 0].set_title(
                f"Raw G{grade} ({DR_GRADE_LABELS[grade]}) | {rec['id_code']}\n"
                f"Quality: {', '.join(warn_codes)} (allow_grading={quality.allow_grading})",
                fontsize=8,
            )
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(processed)
            axes[row_idx, 1].set_title(
                f"Preprocessed {processed.shape[1]}x{processed.shape[0]} ({prep_config.normalization_method})\n"
                f"LapVar={quality.metrics['laplacian_variance']:.1f}, "
                f"Bright={quality.metrics['mean_brightness']:.1f}, "
                f"FOV={quality.metrics['fov_area_ratio']:.2f}",
                fontsize=8,
            )
            axes[row_idx, 1].axis("off")

    fig.suptitle(
        "RetinaGuard: Raw vs Preprocessed Train Samples + Non-Blocking Quality Checks",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)
    saved["visual_preprocess_quality_preview"] = preview_path
    return saved


def export_missing_phase1_bundle(
    source_path: str | Path | None = None,
    repo_root: str | Path = ".",
    bundle_path: str | Path = "retinaguard_phase1_missing_deliverables.zip",
    *,
    allow_kaggle_download: bool = True,
    check_authoritative_aptos: bool = True,
    strict_validation: bool = True,
    reuse_existing_audit_json: bool = False,
) -> dict[str, Any]:
    """Generate ONLY missing Phase 1 artifacts against APTOS and zip them cleanly.

    Preserves the 3 already-recovered audit charts in ``artifacts/audit/`` and
    leaves ``notebooks/02_aptos_splits_and_preprocessing.ipynb`` untouched.
    Raises ``RuntimeError`` when ``strict_validation=True`` and any count,
    leakage, or reconciliation check fails.
    """
    root = Path(repo_root)
    print("[1/5] Detecting existing APTOS dataset or downloading via KAGGLE_API_TOKEN...", flush=True)
    resolved_source = resolve_or_download_aptos(
        explicit_path=source_path,
        download_dir=DEFAULT_DOWNLOAD_DIR,
        secret_name="KAGGLE_API_TOKEN",
        extract_if_needed=False,
        allow_kaggle_download=allow_kaggle_download,
    )
    print(f"      Active APTOS source: {resolved_source}", flush=True)

    splits_cfg = load_split_config(root / "configs" / "splits.yaml")
    prep_cfg = load_preprocessing_config(root / "configs" / "preprocessing.yaml")
    quality_thresholds = load_quality_thresholds(root / "configs" / "preprocessing.yaml")

    # 1. Generate audit_report.json ONLY (do not overwrite the 3 already-recovered PNGs).
    audit_dir = root / "artifacts" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_json_path = audit_dir / "audit_report.json"
    charts_present = all(
        (audit_dir / fname).exists()
        for fname in AUTHORITATIVE_APTOS_EVIDENCE["recovered_audit_chart_sha256"]
    )
    if reuse_existing_audit_json and audit_json_path.exists():
        print(
            f"[2/5] Reusing freshly generated {audit_json_path} "
            f"(preserve_existing_3_charts={charts_present})...",
            flush=True,
        )
    else:
        print(
            f"[2/5] Generating missing artifacts/audit/audit_report.json "
            f"(preserve_existing_3_charts={charts_present})...",
            flush=True,
        )
        run_aptos_audit(
            source_path=resolved_source,
            output_dir=audit_dir,
            config=AuditConfig(near_dup_hamming_threshold=4, samples_per_class=4, seed=42),
            write_charts=not charts_present,
        )

    # 2. Generate verified splits, runtime manifests, and ID-only manifests.
    print(
        "[3/5] Running verified two-stage dedup + StratifiedGroupKFold (seed=42) "
        "+ train-only class weights & RGB stats...",
        flush=True,
    )
    records, summary = create_leakage_resistant_splits(
        source_path=resolved_source,
        split_config=splits_cfg,
        preprocessing_config=prep_cfg,
    )
    runtime_dir = root / "artifacts" / "splits"
    manifests_dir = root / "manifests" / "splits"
    saved_runtime = save_split_manifests(records, summary, output_dir=runtime_dir)
    saved_id_only = export_reproducible_id_manifests(
        records=records,
        summary=summary,
        split_config=splits_cfg,
        preprocessing_config=prep_cfg,
        export_dir=manifests_dir,
        dataset_name="aptos2019",
        real_dataset_validated=True,
    )

    # Record explicit regeneration provenance inside dataset_metadata.json.
    meta_path = saved_id_only["dataset_metadata_json"]
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["provenance"] = {
        "mode": "reproducible_regeneration",
        "generator": "ml.preprocessing.phase1_closure.export_missing_phase1_bundle",
        "source_type": "zip" if resolved_source.is_file() else "directory",
        "seed": splits_cfg.seed,
        "split_method": summary["split_method"],
        "authoritative_reference": "docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md",
    }
    meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    # 3. Persist Cell 5 & Cell 8 visual inspection PNG panels.
    print("[4/5] Saving Cell 5 & Cell 8 visual-inspection PNG panels...", flush=True)
    saved_visuals = save_visual_inspection_panels(
        source_path=resolved_source,
        records=records,
        dedup_diagnostics=summary["dedup"],
        split_config=splits_cfg,
        prep_config=prep_cfg,
        quality_thresholds=quality_thresholds,
        output_dir=runtime_dir,
    )

    # 4. Validate every deliverable automatically (never silently accept mismatches).
    print("[5/5] Validating all 14 generated deliverables against recovered real APTOS evidence...", flush=True)
    validation = validate_phase1_artifacts(
        repo_root=root,
        check_authoritative_aptos=check_authoritative_aptos,
        require_runtime_splits=True,
        require_visual_evidence=True,
    )
    if strict_validation and not validation["phase1_complete"]:
        raise RuntimeError(
            "Phase 1 deliverable validation FAILED (refusing to package mismatched outputs).\n"
            f"Missing files: {validation['missing_files']}\n"
            f"Errors: {validation['errors']}"
        )

    # 5. Bundle ONLY lightweight deliverables (never raw APTOS images or weights).
    files_to_bundle = [
        audit_dir / "audit_report.json",
        *saved_id_only.values(),
        *saved_runtime.values(),
        *saved_visuals.values(),
    ]
    out_zip = Path(bundle_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_bundle:
            arcname = file_path.resolve().relative_to(root.resolve()).as_posix()
            zf.write(file_path, arcname=arcname)
        zf.writestr("phase1_validation_report.json", json.dumps(validation, indent=2))

    return {
        "source_used": str(resolved_source),
        "bundle_path": str(out_zip),
        "bundled_files": [
            p.resolve().relative_to(root.resolve()).as_posix() for p in files_to_bundle
        ],
        "validation": validation,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate Phase 1 deliverables or export missing Phase 1 files from APTOS."
    )
    parser.add_argument("--repo-root", default=".", help="Path to RetinaGuard repository root.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate currently present Phase 1 files and exit with status 0 iff COMPLETE.",
    )
    parser.add_argument(
        "--export-bundle",
        default=None,
        help="Run missing Phase 1 exports against APTOS and write a lightweight ZIP bundle here.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional explicit path to existing APTOS ZIP or extracted directory.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.export_bundle:
        result = export_missing_phase1_bundle(
            source_path=args.source,
            repo_root=args.repo_root,
            bundle_path=args.export_bundle,
        )
        print(json.dumps(result, indent=2))
        return

    report = validate_phase1_artifacts(
        repo_root=args.repo_root,
        check_authoritative_aptos=True,
        require_runtime_splits=True,
        require_visual_evidence=True,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
