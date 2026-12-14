"""Duplicate-group-aware stratified train/val/test splitter for APTOS 2019.

Key design guarantees:
- Splits are built strictly from the labelled APTOS 2019 ``train.csv`` because
  public competition ``test.csv`` has no ground-truth labels.
- Exact byte duplicates (SHA-256) and perceptual near-duplicates (64-bit dHash
  within ``near_dup_hamming_threshold``) are clustered via Union-Find BEFORE
  splitting so no duplicate group ever crosses train/val/test boundaries.
- APTOS 2019 lacks patient identifiers; this module explicitly labels its
  strategy as duplicate-group-aware splitting, NOT patient-level splitting.
- Normalization statistics (RGB mean/std) and balanced class weights are
  computed strictly on training split records only.
- Works directly on an existing APTOS ``.zip`` archive or extracted directory
  without re-downloading or extracting GBs of images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

from ml.preprocessing.aptos_audit import (
    DR_GRADE_LABELS,
    VALID_GRADES,
    _DatasetReader,
    _POPCOUNT_LUT,
    compute_dhash_int,
    validate_train_csv,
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
)

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class SplitConfig:
    """Configuration controlling duplicate grouping and stratified splitting."""

    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    dhash_size: int = 8
    near_dup_hamming_threshold: int = 4
    output_dir: str = "artifacts/splits"
    compute_channel_stats: bool = True


def load_split_config(config_path: str | Path = "configs/splits.yaml") -> SplitConfig:
    """Load ``SplitConfig`` from a YAML file."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ratios = data.get("ratios", {})
    dedup = data.get("dedup", {})
    return SplitConfig(
        seed=int(data.get("seed", 42)),
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        dhash_size=int(dedup.get("dhash_size", 8)),
        near_dup_hamming_threshold=int(dedup.get("near_dup_hamming_threshold", 4)),
        output_dir=str(data.get("output_dir", "artifacts/splits")),
        compute_channel_stats=bool(data.get("compute_channel_stats", True)),
    )


def build_duplicate_groups(
    id_to_sha256: dict[str, str],
    id_to_dhash: dict[str, int],
    max_hamming_distance: int = 4,
) -> dict[str, str]:
    """Cluster exact (SHA-256) and near-duplicate (dHash) images via Union-Find.

    Guarantees deterministic ``dup_group_id`` labels (``grp_<min_member_id>``)
    independent of input dictionary ordering. Every singleton also receives a
    unique ``grp_<id_code>`` identifier.
    """
    ids = sorted(id_to_dhash.keys())
    n = len(ids)
    if n == 0:
        return {}

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Union exact byte duplicates (identical SHA-256).
    sha_first_idx: dict[str, int] = {}
    for idx, img_id in enumerate(ids):
        sha = id_to_sha256[img_id]
        if sha in sha_first_idx:
            union(sha_first_idx[sha], idx)
        else:
            sha_first_idx[sha] = idx

    # 2. Add perceptual matches only when the merged component remains
    # bounded-diameter. Plain Union-Find single-linkage can chain weak matches
    # into enormous components whose endpoints are not similar.
    hashes = {img_id: int(id_to_dhash[img_id]) for img_id in ids}

    def hamming(left: str, right: str) -> int:
        return (hashes[left] ^ hashes[right]).bit_count()

    # Seed components from exact-byte duplicates, then consider near matches
    # deterministically. Every accepted component must be pairwise within the
    # configured dHash radius (complete-linkage constraint).
    component_members: dict[int, set[str]] = defaultdict(set)
    for idx, img_id in enumerate(ids):
        component_members[find(idx)].add(img_id)

    candidates: list[tuple[int, str, str]] = []
    for i, left in enumerate(ids):
        for right in ids[i + 1 :]:
            distance = hamming(left, right)
            if distance <= max_hamming_distance:
                candidates.append((distance, left, right))
    candidates.sort()

    id_to_idx = {img_id: idx for idx, img_id in enumerate(ids)}
    for _, left, right in candidates:
        left_root, right_root = find(id_to_idx[left]), find(id_to_idx[right])
        if left_root == right_root:
            continue
        left_members = component_members[left_root]
        right_members = component_members[right_root]
        if all(
            hamming(a, b) <= max_hamming_distance
            for a in left_members
            for b in right_members
        ):
            merged_members = left_members | right_members
            union(left_root, right_root)
            new_root = find(left_root)
            component_members.pop(left_root, None)
            component_members.pop(right_root, None)
            component_members[new_root] = merged_members

    components: dict[int, list[str]] = defaultdict(list)
    for idx, img_id in enumerate(ids):
        components[find(idx)].append(img_id)

    id_to_group: dict[str, str] = {}
    for members in components.values():
        group_id = f"grp_{min(members)}"
        for member in members:
            id_to_group[member] = group_id
    return id_to_group


def _select_best_sgkf_fold(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    target_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Select one StratifiedGroupKFold holdout fold closest to ``target_fraction``.

    Returns ``(keep_indices, holdout_indices, used_sgkf)``. If ``scikit-learn``
    cannot be loaded (e.g., missing or blocked by OS policy) or too few unique
    groups exist for ``StratifiedGroupKFold``, returns empty arrays with
    ``used_sgkf=False`` so caller falls back cleanly to our deterministic
    NumPy group-stratified allocator.
    """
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

    for keep_pos, hold_pos in sgkf.split(indices, labels, groups):
        if len(keep_pos) == 0 or len(hold_pos) == 0:
            continue
        hold_labels = labels[hold_pos]
        keep_labels = labels[keep_pos]
        hold_frac = len(hold_pos) / total_n

        # Penalize missing classes heavily, then class-proportion L1 error + size drift.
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
    """Deterministic greedy group-stratified fallback when K-fold cannot form splits.

    Assigns whole duplicate groups (never splitting a group) in descending group
    size order to whichever split minimizes weighted class-count and total-count
    deficit relative to target ratios.
    """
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

    # Sort largest groups first, breaking ties reproducibly with a seeded permutation.
    group_ids = sorted(group_members.keys())
    tie_breakers = {gid: float(rng.random()) for gid in group_ids}
    group_ids.sort(key=lambda gid: (-len(group_members[gid]), tie_breakers[gid]))

    group_to_split: dict[str, str] = {}
    remaining_groups = len(group_ids)

    for gid in group_ids:
        members = group_members[gid]
        empty_splits = [s for s in split_names if current_total[s] == 0]
        if empty_splits and remaining_groups <= len(empty_splits):
            # Guarantee every split receives at least one group.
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
    """Assign each record to ``train``, ``val``, or ``test`` respecting ``dup_group_id``.

    Uses two-stage ``StratifiedGroupKFold`` when feasible, falling back to
    deterministic greedy group stratification if group counts are too small or
    an indivisible cluster causes a degenerate fold. Always documents the exact
    method used and any stratification limitations honestly.
    """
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
        "(exact SHA-256 + perceptual dHash), NOT guaranteed patient-level splitting."
    ]

    indices = np.arange(len(records))
    labels = np.array([int(r["diagnosis"]) for r in records], dtype=int)
    groups = np.array([str(r["dup_group_id"]) for r in records])

    # Stage 1: hold out internal labelled test split.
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

    # Validate strict zero-leakage invariants and compute distribution deviation.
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build leakage-resistant train/val/test splits from an APTOS ZIP or directory.

    Reads labelled ``train.csv`` ONLY (competition ``test.csv`` has no labels),
    clusters exact & near-duplicate images, assigns stratified group splits,
    verifies zero leakage, and computes class weights + optional RGB channel
    stats strictly from ``train`` split images only.
    """
    cfg = split_config or SplitConfig()
    prep_cfg = preprocessing_config or PreprocessingConfig()

    with _DatasetReader(source_path) as reader:
        train_csv_entry = reader.find_csv("train.csv")
        if train_csv_entry is None:
            raise FileNotFoundError(f"train.csv not found inside source: {source_path}")

        valid_records, csv_validation = validate_train_csv(reader.read_bytes(train_csv_entry))
        if max_images is not None:
            valid_records = valid_records[:max_images]
        input_row_count = len(valid_records)
        input_ids = [str(rec["id_code"]) for rec in valid_records]
        if len(input_ids) != len(set(input_ids)):
            raise ValueError("Duplicate id_code values remain after train.csv validation; refusing to build splits.")

        # Enforce safe id_code strings to prevent path-traversal risks in manifest paths.
        for rec in valid_records:
            if not SAFE_ID_PATTERN.match(rec["id_code"]):
                raise ValueError(f"Unsafe id_code detected in train.csv: '{rec['id_code']}'")

        image_index = reader.index_train_images()
        skipped_missing: list[str] = []
        skipped_corrupted: list[dict[str, str]] = []
        enriched_records: list[dict[str, Any]] = []
        id_to_sha256: dict[str, str] = {}
        id_to_dhash: dict[str, int] = {}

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
                    dhash_int = compute_dhash_int(img, hash_size=cfg.dhash_size)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                skipped_corrupted.append({"id_code": img_id, "error": str(exc)})
                continue

            id_to_sha256[img_id] = sha256_hex
            id_to_dhash[img_id] = dhash_int
            enriched_records.append(
                {
                    "id_code": img_id,
                    "diagnosis": int(rec["diagnosis"]),
                    "image_entry": entry_path,
                    "sha256": sha256_hex,
                    "dhash": f"{dhash_int:016x}",
                }
            )

        accounted_rows = len(enriched_records) + len(skipped_missing) + len(skipped_corrupted)
        if accounted_rows != input_row_count:
            raise RuntimeError(
                "APTOS row accounting failed: "
                f"input={input_row_count}, valid_images={len(enriched_records)}, "
                f"missing={len(skipped_missing)}, corrupted={len(skipped_corrupted)}."
            )

        id_to_group = build_duplicate_groups(
            id_to_sha256=id_to_sha256,
            id_to_dhash=id_to_dhash,
            max_hamming_distance=cfg.near_dup_hamming_threshold,
        )
        for rec in enriched_records:
            rec["dup_group_id"] = id_to_group[rec["id_code"]]

        # Inspect multi-image duplicate groups and label conflicts.
        groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in enriched_records:
            groups_map[rec["dup_group_id"]].append(rec)
        multi_groups = [members for members in groups_map.values() if len(members) >= 2]
        label_conflict_groups = [
            {
                "dup_group_id": members[0]["dup_group_id"],
                "id_codes": sorted(m["id_code"] for m in members),
                "grades": [m["diagnosis"] for m in sorted(members, key=lambda x: x["id_code"])],
            }
            for members in multi_groups
            if len({m["diagnosis"] for m in members}) > 1
        ]

        assigned_records, split_meta = assign_stratified_group_splits(
            enriched_records,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
            seed=cfg.seed,
        )

        # Compute balanced class weights strictly from training split ONLY.
        train_only_records = [r for r in assigned_records if r["split"] == "train"]
        train_class_weights = compute_train_class_weights(
            train_only_records, num_classes=len(VALID_GRADES), strict_train_only=True
        )

        # Optionally compute RGB channel mean/std strictly on preprocessed training images.
        train_channel_stats: dict[str, Any] | None = None
        if cfg.compute_channel_stats:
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
    if label_conflict_groups:
        limitations.append(
            f"Detected {len(label_conflict_groups)} duplicate/near-duplicate group(s) with "
            "conflicting diagnosis labels in APTOS train.csv; all members of each conflicting "
            "group were kept inside the same split so they cannot leak across boundaries."
        )

    summary: dict[str, Any] = {
        "source_path": str(source_path),
        "seed": cfg.seed,
        "split_method": split_meta["method"],
        "requested_ratios": split_meta["requested_ratios"],
        "dedup": {
            "dhash_size": cfg.dhash_size,
            "near_dup_hamming_threshold": cfg.near_dup_hamming_threshold,
            "multi_image_duplicate_groups": len(multi_groups),
            "images_in_duplicate_groups": sum(len(g) for g in multi_groups),
            "label_conflict_group_count": len(label_conflict_groups),
            "label_conflict_groups_sample": label_conflict_groups[:20],
        },
        "csv_validation": csv_validation,
        "row_accounting": {
            "input_labelled_rows": input_row_count,
            "assigned_to_splits": len(enriched_records),
            "skipped_missing_images": len(skipped_missing),
            "skipped_corrupted_images": len(skipped_corrupted),
            "accounted_rows": accounted_rows,
            "accounting_passed": accounted_rows == input_row_count,
            "missing_id_codes_sample": skipped_missing[:20],
            "corrupted_id_codes_sample": [item["id_code"] for item in skipped_corrupted[:20]],
        },
        "skipped_missing_images": len(skipped_missing),
        "skipped_corrupted_images": len(skipped_corrupted),
        "isolation_summary": split_meta["isolation_summary"],
        "stratification_limitations": limitations,
        "train_only_class_weights": {
            str(k): v for k, v in sorted(train_class_weights.items())
        },
        "train_only_channel_stats": train_channel_stats,
        "preprocessing_config_used_for_stats": (
            {
                "target_size": prep_cfg.target_size,
                "normalization_method": prep_cfg.normalization_method,
                "border_threshold": prep_cfg.border_threshold,
            }
            if cfg.compute_channel_stats
            else None
        ),
        "grade_labels": {str(k): v for k, v in DR_GRADE_LABELS.items()},
    }
    return assigned_records, summary


def save_split_manifests(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path = "artifacts/splits",
) -> dict[str, Path]:
    """Write ``all_splits.csv``, per-split CSVs, and ``split_summary.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = ["id_code", "diagnosis", "split", "dup_group_id", "sha256", "dhash", "image_entry"]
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
        help="Optional override for manifest output directory (default from splits.yaml).",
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
            dhash_size=split_cfg.dhash_size,
            near_dup_hamming_threshold=split_cfg.near_dup_hamming_threshold,
            output_dir=split_cfg.output_dir,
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

    print(
        json.dumps(
            {
                "split_method": summary["split_method"],
                "splits": summary["isolation_summary"]["splits"],
                "dedup": {
                    "multi_image_duplicate_groups": summary["dedup"]["multi_image_duplicate_groups"],
                    "label_conflict_group_count": summary["dedup"]["label_conflict_group_count"],
                },
                "train_only_class_weights": summary["train_only_class_weights"],
                "train_only_channel_stats": summary["train_only_channel_stats"],
                "stratification_limitations": summary["stratification_limitations"],
                "saved_manifests": {k: str(v) for k, v in saved.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
