"""Duplicate-group-aware stratified train/val/test splitter for APTOS 2019.

Key design guarantees:
- Splits are built strictly from the labelled APTOS 2019 ``train.csv`` because
  public competition ``test.csv`` has no ground-truth labels.
- Exact byte duplicates (SHA-256) are always grouped together.
- Near-duplicate detection crops black borders before hashing, uses dual
  64-bit ``pHash`` + ``dHash`` candidate matching, verifies candidates with
  masked Pearson NCC and masked SSIM on 64x64 cropped interiors, and uses
  bounded-diameter complete-linkage clustering to prevent transitive
  mega-clusters.
- APTOS 2019 lacks patient identifiers; this module explicitly labels its
  strategy as duplicate-group-aware splitting, NOT patient-level splitting.
- Row accounting is explicitly reconciled (CSV rows -> valid labelled ->
  train + val + test + missing + corrupted) and asserted via ValueError.
- Normalization statistics (RGB mean/std) and balanced class weights are
  computed strictly on training split records only.
- Supports exporting lightweight, version-controllable ID-only split manifests
  (`id_code,diagnosis,split,dup_group_id`) alongside config snapshot and
  metadata JSON (never image data).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

from ml.preprocessing.aptos_audit import (
    DR_GRADE_LABELS,
    VALID_GRADES,
    _DatasetReader,
    validate_train_csv,
)
from ml.preprocessing.dedup import (
    DedupConfig,
    ImageDedupFeature,
    cluster_verified_duplicates,
    extract_dedup_feature,
)
from ml.preprocessing.fundus import (
    PreprocessingConfig,
    load_preprocessing_config,
    preprocess_fundus_image,
)
from ml.preprocessing.isolation import (
    assert_no_split_leakage,
    compute_train_channel_stats,
    compute_train_class_weights,
    reconcile_dataset_accounting,
)

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_FORBIDDEN_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".zip"})


@dataclass(frozen=True)
class SplitConfig:
    """Configuration controlling verified duplicate grouping and stratified splitting."""

    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    dedup: DedupConfig = DedupConfig()
    output_dir: str = "artifacts/splits"
    reproducible_manifest_dir: str = "manifests/splits"
    compute_channel_stats: bool = True


@dataclass
class DuplicateAnalysis:
    """Intermediate output of duplicate grouping prior to split assignment.

    Separating duplicate analysis from split assignment lets Notebook 02
    inspect cluster sizes, diameters, threshold sensitivity, and sample images
    from the largest and label-conflicting groups BEFORE generating splits.
    """

    source_path: str
    records: list[dict[str, Any]]
    csv_validation: dict[str, Any]
    labelled_rows_processed: int
    skipped_missing: list[str]
    skipped_corrupted: list[dict[str, str]]
    dedup_diagnostics: dict[str, Any]


def load_split_config(config_path: str | Path = "configs/splits.yaml") -> SplitConfig:
    """Load ``SplitConfig`` (including nested ``DedupConfig``) from a YAML file."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ratios = data.get("ratios", {})
    dedup_raw = data.get("dedup", {})
    dedup_cfg = DedupConfig(
        border_threshold=int(dedup_raw.get("border_threshold", 10)),
        min_crop_fraction=float(dedup_raw.get("min_crop_fraction", 0.25)),
        thumb_size=int(dedup_raw.get("thumb_size", 64)),
        hash_size=int(dedup_raw.get("hash_size", 8)),
        phash_highfreq_factor=int(dedup_raw.get("phash_highfreq_factor", 4)),
        max_phash_distance=int(dedup_raw.get("max_phash_distance", 12)),
        max_dhash_distance=int(dedup_raw.get("max_dhash_distance", 12)),
        min_ncc=float(dedup_raw.get("min_ncc", 0.88)),
        min_ssim=float(dedup_raw.get("min_ssim", 0.80)),
        max_cluster_phash_diameter=int(dedup_raw.get("max_cluster_phash_diameter", 14)),
        max_cluster_dhash_diameter=int(dedup_raw.get("max_cluster_dhash_diameter", 14)),
        min_cluster_ncc=float(dedup_raw.get("min_cluster_ncc", 0.85)),
        min_cluster_ssim=float(dedup_raw.get("min_cluster_ssim", 0.75)),
        max_cluster_size=int(dedup_raw.get("max_cluster_size", 20)),
    )
    return SplitConfig(
        seed=int(data.get("seed", 42)),
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        dedup=dedup_cfg,
        output_dir=str(data.get("output_dir", "artifacts/splits")),
        reproducible_manifest_dir=str(
            data.get("reproducible_manifest_dir", "manifests/splits")
        ),
        compute_channel_stats=bool(data.get("compute_channel_stats", True)),
    )


def analyze_aptos_duplicates(
    source_path: str | Path,
    split_config: SplitConfig | None = None,
    max_images: int | None = None,
) -> DuplicateAnalysis:
    """Validate ``train.csv``, extract cropped hashes/thumbnails, and cluster duplicates.

    Runs BEFORE split generation so callers (such as Notebook 02) can verify
    group sizes, cluster diameters, blocked chaining edges, and visual pairs
    from the largest and conflicting groups before committing to a split.
    """
    cfg = split_config or SplitConfig()

    with _DatasetReader(source_path) as reader:
        train_csv_entry = reader.find_csv("train.csv")
        if train_csv_entry is None:
            raise FileNotFoundError(f"train.csv not found inside source: {source_path}")

        valid_records, csv_validation = validate_train_csv(reader.read_bytes(train_csv_entry))
        if max_images is not None:
            valid_records = valid_records[:max_images]

        for rec in valid_records:
            if not SAFE_ID_PATTERN.match(rec["id_code"]):
                raise ValueError(f"Unsafe id_code detected in train.csv: '{rec['id_code']}'")

        image_index = reader.index_train_images()
        skipped_missing: list[str] = []
        skipped_corrupted: list[dict[str, str]] = []
        features: list[ImageDedupFeature] = []
        entry_by_id: dict[str, str] = {}

        for rec in valid_records:
            img_id = rec["id_code"]
            entry_path = image_index.get(img_id)
            if entry_path is None:
                skipped_missing.append(img_id)
                continue

            raw_bytes = reader.read_bytes(entry_path)
            sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                skipped_corrupted.append({"id_code": img_id, "error": str(exc)})
                continue

            feat = extract_dedup_feature(
                id_code=img_id,
                diagnosis=int(rec["diagnosis"]),
                sha256=sha256_hex,
                image_rgb=rgb,
                config=cfg.dedup,
            )
            features.append(feat)
            entry_by_id[img_id] = entry_path

    id_to_group, dedup_diagnostics = cluster_verified_duplicates(
        features=features,
        config=cfg.dedup,
    )

    enriched_records = [
        {
            "id_code": feat.id_code,
            "diagnosis": feat.diagnosis,
            "image_entry": entry_by_id[feat.id_code],
            "sha256": feat.sha256,
            "phash": f"{feat.phash:016x}",
            "dhash": f"{feat.dhash:016x}",
            "dup_group_id": id_to_group[feat.id_code],
        }
        for feat in features
    ]

    return DuplicateAnalysis(
        source_path=str(source_path),
        records=enriched_records,
        csv_validation=csv_validation,
        labelled_rows_processed=len(valid_records),
        skipped_missing=skipped_missing,
        skipped_corrupted=skipped_corrupted,
        dedup_diagnostics=dedup_diagnostics,
    )


def _select_best_sgkf_fold(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    target_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Select one StratifiedGroupKFold holdout fold closest to ``target_fraction``."""
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except (ImportError, OSError):
        return np.array([], dtype=int), np.array([], dtype=int), False

    unique_groups = np.unique(groups)
    desired_folds = max(2, int(round(1.0 / target_fraction)))
    n_splits = min(desired_folds, len(unique_groups))
    if n_splits < 2:
        return np.array([], dtype=int), np.array([], dtype=int), False

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_counts = Counter(int(y) for y in labels)
    total_n = len(labels)
    global_props = {c: cnt / total_n for c, cnt in global_counts.items()}

    best_score: float | None = None
    best_pair: tuple[np.ndarray, np.ndarray] | None = None

    try:
        split_pairs = list(sgkf.split(indices, labels, groups))
    except ValueError:
        return np.array([], dtype=int), np.array([], dtype=int), False

    for keep_pos, hold_pos in split_pairs:
        if len(keep_pos) == 0 or len(hold_pos) == 0:
            continue
        hold_labels = labels[hold_pos]
        keep_labels = labels[keep_pos]
        hold_frac = len(hold_pos) / total_n

        hold_counts = Counter(int(y) for y in hold_labels)
        keep_counts = Counter(int(y) for y in keep_labels)
        missing_hold = sum(1 for c in global_counts if hold_counts.get(c, 0) == 0)
        missing_keep = sum(1 for c in global_counts if keep_counts.get(c, 0) == 0)
        prop_error = sum(
            abs((hold_counts.get(c, 0) / len(hold_pos)) - global_props[c])
            for c in global_counts
        )
        size_error = abs(hold_frac - target_fraction)
        score = 10.0 * (missing_hold + missing_keep) + 2.0 * prop_error + size_error

        if best_score is None or score < best_score:
            best_score = score
            best_pair = (indices[keep_pos], indices[hold_pos])

    if best_pair is None:
        return np.array([], dtype=int), np.array([], dtype=int), False
    return best_pair[0], best_pair[1], True


def _greedy_group_split(
    records: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Deterministic greedy group-stratified fallback when K-fold cannot form splits."""
    rng = np.random.default_rng(seed)
    group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        group_members[rec["dup_group_id"]].append(rec)

    if len(group_members) < 3:
        raise ValueError(
            f"Need at least 3 distinct duplicate groups to form train/val/test; "
            f"found only {len(group_members)}."
        )

    total_n = len(records)
    total_by_class = Counter(int(r["diagnosis"]) for r in records)
    split_names = ("train", "val", "test")
    target_total = {s: ratios[s] * total_n for s in split_names}
    target_class = {
        s: {c: ratios[s] * cnt for c, cnt in total_by_class.items()} for s in split_names
    }
    current_total = {s: 0 for s in split_names}
    current_class = {s: Counter() for s in split_names}

    group_ids = sorted(group_members.keys())
    tie_breakers = {gid: float(rng.random()) for gid in group_ids}
    group_ids.sort(key=lambda gid: (-len(group_members[gid]), tie_breakers[gid]))

    group_to_split: dict[str, str] = {}
    remaining_groups = len(group_ids)

    for gid in group_ids:
        members = group_members[gid]
        empty_splits = [s for s in split_names if current_total[s] == 0]
        if empty_splits and remaining_groups <= len(empty_splits):
            chosen = empty_splits[0]
        else:
            best_split = split_names[0]
            best_cost: float | None = None
            member_counts = Counter(int(m["diagnosis"]) for m in members)
            for s in split_names:
                new_total = current_total[s] + len(members)
                size_pen = ((new_total - target_total[s]) / max(1.0, target_total[s])) ** 2
                class_pen = 0.0
                for c, add_cnt in member_counts.items():
                    tgt = max(0.5, target_class[s][c])
                    class_pen += (((current_class[s][c] + add_cnt) - target_class[s][c]) / tgt) ** 2
                cost = size_pen + 2.0 * class_pen
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_split = s
            chosen = best_split

        group_to_split[gid] = chosen
        current_total[chosen] += len(members)
        for m in members:
            current_class[chosen][int(m["diagnosis"])] += 1
        remaining_groups -= 1

    return group_to_split


def assign_stratified_group_splits(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign each record to ``train``, ``val``, or ``test`` respecting ``dup_group_id``."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0; got train={train_ratio}, val={val_ratio}, test={test_ratio}."
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios (train, val, test) must be strictly positive.")

    unique_groups = {r["dup_group_id"] for r in records}
    if len(unique_groups) < 3:
        raise ValueError(
            f"At least 3 unique duplicate groups are required for train/val/test; found {len(unique_groups)}."
        )

    limitations: list[str] = [
        "APTOS 2019 does not contain patient identifiers; splitting is duplicate-group-aware "
        "(exact SHA-256 + border-cropped pHash/dHash + Stage-2 NCC/SSIM verified bounded-diameter clusters), "
        "NOT guaranteed patient-level splitting."
    ]

    indices = np.arange(len(records))
    labels = np.array([int(r["diagnosis"]) for r in records], dtype=int)
    groups = np.array([str(r["dup_group_id"]) for r in records])

    tv_idx, test_idx, ok_stage1 = _select_best_sgkf_fold(
        indices, labels, groups, target_fraction=test_ratio, seed=seed
    )

    used_method = "StratifiedGroupKFold"
    if ok_stage1 and len(np.unique(groups[tv_idx])) >= 2:
        val_fraction_within_tv = val_ratio / (train_ratio + val_ratio)
        train_idx, val_idx, ok_stage2 = _select_best_sgkf_fold(
            tv_idx,
            labels[tv_idx],
            groups[tv_idx],
            target_fraction=val_fraction_within_tv,
            seed=seed + 1,
        )
    else:
        train_idx, val_idx, ok_stage2 = np.array([], dtype=int), np.array([], dtype=int), False

    if ok_stage1 and ok_stage2 and len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0:
        split_by_index: dict[int, str] = {}
        for i in train_idx:
            split_by_index[int(i)] = "train"
        for i in val_idx:
            split_by_index[int(i)] = "val"
        for i in test_idx:
            split_by_index[int(i)] = "test"
        assigned = [{**rec, "split": split_by_index[idx]} for idx, rec in enumerate(records)]
    else:
        used_method = "deterministic_group_stratified"
        limitations.append(
            "Used deterministic NumPy group-stratified assignment (StratifiedGroupKFold "
            "unavailable or group counts too small for three balanced folds)."
        )
        group_to_split = _greedy_group_split(
            records,
            ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
            seed=seed,
        )
        assigned = [{**rec, "split": group_to_split[rec["dup_group_id"]]} for rec in records]

    isolation_summary = assert_no_split_leakage(assigned)

    if isolation_summary["max_class_percentage_deviation"] > 1.5:
        limitations.append(
            f"Duplicate-group constraints caused up to "
            f"{isolation_summary['max_class_percentage_deviation']:.2f}% absolute class-proportion "
            f"deviation from global train.csv distribution across splits."
        )
    if isolation_summary["missing_classes_by_split"]:
        limitations.append(
            "One or more splits could not receive every DR grade due to small group count: "
            f"{isolation_summary['missing_classes_by_split']}."
        )

    return assigned, {
        "method": used_method,
        "requested_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "isolation_summary": isolation_summary,
        "stratification_limitations": limitations,
    }


def create_leakage_resistant_splits(
    source_path: str | Path,
    split_config: SplitConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    max_images: int | None = None,
    precomputed_analysis: DuplicateAnalysis | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build leakage-resistant train/val/test splits with reconciled row accounting.

    Accepts an optional ``precomputed_analysis`` returned by
    ``analyze_aptos_duplicates`` so Notebook 02 can validate duplicate groups
    visually first without decoding the entire dataset twice.
    """
    cfg = split_config or SplitConfig()
    prep_cfg = preprocessing_config or PreprocessingConfig()

    analysis = precomputed_analysis or analyze_aptos_duplicates(
        source_path=source_path,
        split_config=cfg,
        max_images=max_images,
    )

    assigned_records, split_meta = assign_stratified_group_splits(
        analysis.records,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )

    # Hard row-level accounting reconciliation assertion.
    accounting = reconcile_dataset_accounting(
        csv_validation=analysis.csv_validation,
        assigned_records=assigned_records,
        skipped_missing_images=len(analysis.skipped_missing),
        skipped_corrupted_images=len(analysis.skipped_corrupted),
        expected_labelled_rows=analysis.labelled_rows_processed,
    )

    # Compute balanced class weights strictly from training split ONLY.
    train_only_records = [r for r in assigned_records if r["split"] == "train"]
    train_class_weights = compute_train_class_weights(
        train_only_records, num_classes=len(VALID_GRADES), strict_train_only=True
    )

    # Optionally compute RGB channel mean/std strictly on preprocessed training images.
    train_channel_stats: dict[str, Any] | None = None
    if cfg.compute_channel_stats:
        with _DatasetReader(source_path) as reader:
            def _load_preprocessed_train_rgb(rec: dict[str, Any]) -> np.ndarray:
                raw = reader.read_bytes(rec["image_entry"])
                with Image.open(io.BytesIO(raw)) as img:
                    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
                return preprocess_fundus_image(rgb, config=prep_cfg)

            train_channel_stats = compute_train_channel_stats(
                train_only_records,
                image_loader=_load_preprocessed_train_rgb,
                strict_train_only=True,
            )

    limitations = list(split_meta["stratification_limitations"])
    dedup_diag = analysis.dedup_diagnostics
    if dedup_diag["label_conflict_group_count"] > 0:
        limitations.append(
            f"Detected {dedup_diag['label_conflict_group_count']} verified duplicate/near-duplicate "
            "group(s) with conflicting diagnosis labels in APTOS train.csv; all members of each "
            "conflicting group were kept inside the same split so they cannot leak across boundaries."
        )
    if dedup_diag["blocked_chaining_edge_count"] > 0:
        limitations.append(
            f"Bounded-diameter complete-linkage clustering blocked "
            f"{dedup_diag['blocked_chaining_edge_count']} transitive bridge edge(s) to prevent "
            "false-positive mega-clusters."
        )

    summary: dict[str, Any] = {
        "source_path": str(source_path),
        "seed": cfg.seed,
        "split_method": split_meta["method"],
        "requested_ratios": split_meta["requested_ratios"],
        "accounting": accounting,
        "dedup": dedup_diag,
        "csv_validation": analysis.csv_validation,
        "skipped_missing_images": len(analysis.skipped_missing),
        "skipped_missing_examples": analysis.skipped_missing[:20],
        "skipped_corrupted_images": len(analysis.skipped_corrupted),
        "skipped_corrupted_examples": analysis.skipped_corrupted[:20],
        "isolation_summary": split_meta["isolation_summary"],
        "stratification_limitations": limitations,
        "train_only_class_weights": {
            str(k): v for k, v in sorted(train_class_weights.items())
        },
        "train_only_channel_stats": train_channel_stats,
        "preprocessing_config_used_for_stats": (
            asdict(prep_cfg) if cfg.compute_channel_stats else None
        ),
        "grade_labels": {str(k): v for k, v in DR_GRADE_LABELS.items()},
    }
    return assigned_records, summary


def save_split_manifests(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path = "artifacts/splits",
) -> dict[str, Path]:
    """Write full runtime manifests (with archive paths & hashes) under gitignored output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id_code",
        "diagnosis",
        "split",
        "dup_group_id",
        "sha256",
        "phash",
        "dhash",
        "image_entry",
    ]
    paths: dict[str, Path] = {}

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

    all_path = out_dir / "all_splits.csv"
    _write_csv(all_path, records)
    paths["all_splits_csv"] = all_path

    for split_name in ("train", "val", "test"):
        split_rows = [r for r in records if r["split"] == split_name]
        split_path = out_dir / f"{split_name}.csv"
        _write_csv(split_path, split_rows)
        paths[f"{split_name}_csv"] = split_path

    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["split_summary_json"] = summary_path
    return paths


def export_reproducible_id_manifests(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    split_config: SplitConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    export_dir: str | Path = "manifests/splits",
    dataset_name: str = "aptos2019",
    real_dataset_validated: bool = False,
) -> dict[str, Path]:
    """Export version-controllable ID-only split manifests, config snapshot, and metadata.

    Strictly writes ONLY:
    - ``train_ids.csv``, ``val_ids.csv``, ``test_ids.csv`` with columns
      ``id_code,diagnosis,split,dup_group_id`` (no image bytes, no local filesystem paths).
    - ``split_config_snapshot.yaml``
    - ``dataset_metadata.json``

    Raises:
        ValueError: If any image or archive file is found inside ``export_dir``
            or if dataset accounting is not reconciled.
    """
    if not summary.get("accounting", {}).get("reconciled", False):
        raise ValueError("Refusing to export ID manifests before dataset accounting is reconciled.")

    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Guard against accidentally mixing image/archive files into the tracked manifest folder.
    for existing in out_dir.iterdir():
        if existing.is_file() and existing.suffix.lower() in _FORBIDDEN_IMAGE_EXTS:
            raise ValueError(
                f"Forbidden image/archive file found inside version-controlled manifest dir: {existing}"
            )

    id_columns = ["id_code", "diagnosis", "split", "dup_group_id"]
    paths: dict[str, Path] = {}

    for split_name in ("train", "val", "test"):
        split_rows = sorted(
            (r for r in records if r["split"] == split_name),
            key=lambda r: r["id_code"],
        )
        csv_path = out_dir / f"{split_name}_ids.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=id_columns)
            writer.writeheader()
            for r in split_rows:
                writer.writerow({col: r[col] for col in id_columns})
        paths[f"{split_name}_ids_csv"] = csv_path

    config_snapshot = {
        "dataset": dataset_name,
        "seed": split_config.seed,
        "ratios": {
            "train": split_config.train_ratio,
            "val": split_config.val_ratio,
            "test": split_config.test_ratio,
        },
        "dedup": asdict(split_config.dedup),
        "preprocessing": asdict(preprocessing_config) if preprocessing_config else None,
    }
    config_path = out_dir / "split_config_snapshot.yaml"
    config_path.write_text(yaml.safe_dump(config_snapshot, sort_keys=False), encoding="utf-8")
    paths["split_config_snapshot_yaml"] = config_path

    metadata = {
        "dataset_name": dataset_name,
        "real_dataset_validated": bool(real_dataset_validated),
        "split_method": summary["split_method"],
        "seed": summary["seed"],
        "requested_ratios": summary["requested_ratios"],
        "accounting": summary["accounting"],
        "isolation_summary": summary["isolation_summary"],
        "dedup_diagnostics": summary["dedup"],
        "stratification_limitations": summary["stratification_limitations"],
        "train_only_class_weights": summary["train_only_class_weights"],
        "train_only_channel_stats": summary["train_only_channel_stats"],
        "grade_labels": summary["grade_labels"],
    }
    metadata_path = out_dir / "dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    paths["dataset_metadata_json"] = metadata_path
    return paths


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate leakage-resistant APTOS 2019 train/val/test splits from train.csv."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to existing APTOS 2019 .zip archive or extracted directory.",
    )
    parser.add_argument(
        "--splits-config",
        default="configs/splits.yaml",
        help="Path to split YAML config (default: configs/splits.yaml).",
    )
    parser.add_argument(
        "--preprocessing-config",
        default="configs/preprocessing.yaml",
        help="Path to preprocessing YAML config (default: configs/preprocessing.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override for runtime manifest output directory (default from splits.yaml).",
    )
    parser.add_argument(
        "--export-id-manifests",
        default=None,
        help="Optional directory to export version-controllable ID-only manifests and metadata.",
    )
    parser.add_argument(
        "--skip-channel-stats",
        action="store_true",
        help="Skip computing preprocessed train-only RGB channel mean/std.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images processed (smoke testing only).",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    split_cfg = load_split_config(args.splits_config)
    if args.skip_channel_stats:
        split_cfg = SplitConfig(
            seed=split_cfg.seed,
            train_ratio=split_cfg.train_ratio,
            val_ratio=split_cfg.val_ratio,
            test_ratio=split_cfg.test_ratio,
            dedup=split_cfg.dedup,
            output_dir=split_cfg.output_dir,
            reproducible_manifest_dir=split_cfg.reproducible_manifest_dir,
            compute_channel_stats=False,
        )

    prep_cfg = load_preprocessing_config(args.preprocessing_config)
    records, summary = create_leakage_resistant_splits(
        source_path=args.source,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
        max_images=args.max_images,
    )
    out_dir = args.output_dir or split_cfg.output_dir
    saved = save_split_manifests(records, summary, output_dir=out_dir)

    exported = None
    if args.export_id_manifests:
        exported = export_reproducible_id_manifests(
            records=records,
            summary=summary,
            split_config=split_cfg,
            preprocessing_config=prep_cfg,
            export_dir=args.export_id_manifests,
            real_dataset_validated=(args.max_images is None),
        )

    print(
        json.dumps(
            {
                "split_method": summary["split_method"],
                "accounting": summary["accounting"],
                "dedup_summary": {
                    "exact_duplicate_groups": summary["dedup"]["exact_duplicate_groups"],
                    "multi_image_duplicate_groups": summary["dedup"]["multi_image_duplicate_groups"],
                    "max_group_size": summary["dedup"]["max_group_size"],
                    "max_cluster_phash_diameter": summary["dedup"]["max_cluster_phash_diameter"],
                    "max_cluster_dhash_diameter": summary["dedup"]["max_cluster_dhash_diameter"],
                    "blocked_chaining_edge_count": summary["dedup"]["blocked_chaining_edge_count"],
                    "label_conflict_group_count": summary["dedup"]["label_conflict_group_count"],
                },
                "train_only_class_weights": summary["train_only_class_weights"],
                "train_only_channel_stats": summary["train_only_channel_stats"],
                "saved_manifests": {k: str(v) for k, v in saved.items()},
                "exported_id_manifests": (
                    {k: str(v) for k, v in exported.items()} if exported else None
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
