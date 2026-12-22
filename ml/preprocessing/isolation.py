"""Strict split-isolation, accounting reconciliation, and train-only statistics.

Guarantees that:
1. No `id_code`, exact SHA-256 hash, or `dup_group_id` crosses between `train`,
   `val`, and `test`.
2. Dataset accounting reconciles exactly:
   - `csv_total_rows == valid_labelled_rows + invalid/missing/duplicate CSV rows`
   - `valid_labelled_rows == assigned_total + skipped_missing + skipped_corrupted`
   - `assigned_total == train + val + test`
3. External benchmarks (IDRiD, Messidor-2) remain completely isolated from
   internal splits.
4. Normalization statistics and class weights are computed strictly from
   `train` rows only — never from validation, test, or external data.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable

import numpy as np

from ml.preprocessing.aptos_audit import DR_GRADE_LABELS, VALID_GRADES

VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


def reconcile_dataset_accounting(
    csv_validation: dict[str, Any],
    assigned_records: list[dict[str, Any]],
    skipped_missing_images: int,
    skipped_corrupted_images: int,
    expected_labelled_rows: int | None = None,
) -> dict[str, Any]:
    """Verify and return exact row-level accounting across CSV, skips, and splits.

    Raises:
        ValueError: If any row is lost, double-counted, or fails to reconcile.
    """
    csv_total = int(csv_validation["total_rows"])
    valid_labelled = int(csv_validation["valid_labelled_rows"])
    missing_id = int(csv_validation["missing_id_rows"])
    missing_label = int(csv_validation["missing_label_rows"])
    invalid_label = int(csv_validation["invalid_label_count"])
    duplicate_id = int(csv_validation["duplicate_id_count"])

    reconstructed_csv_total = (
        valid_labelled + missing_id + missing_label + invalid_label + duplicate_id
    )
    if reconstructed_csv_total != csv_total:
        raise ValueError(
            "CSV validation accounting mismatch: "
            f"total_rows={csv_total} != valid({valid_labelled}) + missing_id({missing_id}) "
            f"+ missing_label({missing_label}) + invalid_label({invalid_label}) "
            f"+ duplicate_id({duplicate_id}) = {reconstructed_csv_total}."
        )

    split_counts = Counter(str(r.get("split", "")) for r in assigned_records)
    train_n = split_counts.get("train", 0)
    val_n = split_counts.get("val", 0)
    test_n = split_counts.get("test", 0)
    assigned_total = len(assigned_records)

    if train_n + val_n + test_n != assigned_total:
        raise ValueError(
            f"Assigned split counts mismatch: train({train_n}) + val({val_n}) + "
            f"test({test_n}) != assigned_total({assigned_total})."
        )

    target_labelled = (
        int(expected_labelled_rows) if expected_labelled_rows is not None else valid_labelled
    )
    reconstructed_labelled = assigned_total + int(skipped_missing_images) + int(skipped_corrupted_images)
    if reconstructed_labelled != target_labelled:
        raise ValueError(
            "Labelled row accounting mismatch: "
            f"labelled_rows={target_labelled} != assigned({assigned_total}) + "
            f"skipped_missing({skipped_missing_images}) + "
            f"skipped_corrupted({skipped_corrupted_images}) = {reconstructed_labelled}."
        )

    return {
        "reconciled": True,
        "csv_total_rows": csv_total,
        "csv_valid_labelled_rows": valid_labelled,
        "labelled_rows_processed": target_labelled,
        "csv_dropped_rows": {
            "missing_id_rows": missing_id,
            "missing_label_rows": missing_label,
            "invalid_label_rows": invalid_label,
            "duplicate_id_rows": duplicate_id,
        },
        "skipped_missing_images": int(skipped_missing_images),
        "skipped_corrupted_images": int(skipped_corrupted_images),
        "assigned_total": assigned_total,
        "assigned_by_split": {
            "train": train_n,
            "val": val_n,
            "test": test_n,
        },
    }


def assert_no_split_leakage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate that internal train/val/test splits have zero leakage.

    Each record must include:
        ``id_code``, ``diagnosis``, ``sha256``, ``dup_group_id``, ``split``.
    Optional keys ``phash`` and ``dhash`` are also inspected for diagnostics.

    Raises:
        ValueError: If any split is empty, any ``id_code`` is duplicated, or any
            ``dup_group_id`` or exact ``sha256`` crosses split boundaries.

    Returns:
        Structured summary of row counts, group counts, per-split class
        distributions, cross-split hash collision notes, and max class-proportion
        deviation from global ratios.
    """
    if not records:
        raise ValueError("Cannot verify split isolation on an empty record list.")

    required_keys = {"id_code", "diagnosis", "sha256", "dup_group_id", "split"}
    seen_ids: set[str] = set()
    split_ids: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_groups: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_sha256: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_phash: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_dhash: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_grades: dict[str, Counter[int]] = {s: Counter() for s in VALID_SPLITS}
    global_grades: Counter[int] = Counter()

    for idx, rec in enumerate(records):
        missing = required_keys - set(rec.keys())
        if missing:
            raise ValueError(f"Record at index {idx} missing required keys: {sorted(missing)}")

        split = str(rec["split"])
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}' for id_code '{rec['id_code']}'.")

        img_id = str(rec["id_code"])
        if img_id in seen_ids:
            raise ValueError(f"Duplicate id_code detected across split records: '{img_id}'.")
        seen_ids.add(img_id)

        grade = int(rec["diagnosis"])
        if grade not in VALID_GRADES:
            raise ValueError(f"Invalid diagnosis grade {grade} for id_code '{img_id}'.")

        split_ids[split].add(img_id)
        split_groups[split].add(str(rec["dup_group_id"]))
        split_sha256[split].add(str(rec["sha256"]))
        if "phash" in rec and rec["phash"] is not None:
            split_phash[split].add(str(rec["phash"]))
        if "dhash" in rec and rec["dhash"] is not None:
            split_dhash[split].add(str(rec["dhash"]))
        split_grades[split][grade] += 1
        global_grades[grade] += 1

    for split in ("train", "val", "test"):
        if not split_ids[split]:
            raise ValueError(f"Split '{split}' is empty; all three splits must be non-empty.")

    # Hard boundary checks: zero id_code, dup_group_id, or exact SHA-256 overlap.
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    cross_split_exact_phash_collisions = 0
    cross_split_exact_dhash_collisions = 0
    for left, right in pairs:
        group_overlap = split_groups[left] & split_groups[right]
        if group_overlap:
            sample = sorted(group_overlap)[:5]
            raise ValueError(
                f"Duplicate-group leakage between '{left}' and '{right}': {sample}"
            )
        sha_overlap = split_sha256[left] & split_sha256[right]
        if sha_overlap:
            sample = sorted(sha_overlap)[:5]
            raise ValueError(
                f"Exact SHA-256 image leakage between '{left}' and '{right}': {sample}"
            )
        cross_split_exact_phash_collisions += len(split_phash[left] & split_phash[right])
        cross_split_exact_dhash_collisions += len(split_dhash[left] & split_dhash[right])

    total_n = len(records)
    global_pct = {g: (global_grades[g] / total_n) for g in sorted(VALID_GRADES)}

    per_split_summary: dict[str, Any] = {}
    max_abs_pct_deviation = 0.0
    missing_classes_by_split: dict[str, list[int]] = {}

    for split in ("train", "val", "test"):
        n_split = len(split_ids[split])
        class_breakdown = []
        missing_in_split = []
        for g in sorted(VALID_GRADES):
            cnt = split_grades[split][g]
            frac = cnt / n_split
            if global_grades[g] > 0 and cnt == 0:
                missing_in_split.append(g)
            deviation = abs(frac - global_pct[g]) * 100.0
            if deviation > max_abs_pct_deviation:
                max_abs_pct_deviation = deviation
            class_breakdown.append(
                {
                    "grade": g,
                    "label": DR_GRADE_LABELS[g],
                    "count": cnt,
                    "percentage": round(frac * 100.0, 2),
                }
            )
        if missing_in_split:
            missing_classes_by_split[split] = missing_in_split

        per_split_summary[split] = {
            "count": n_split,
            "percentage_of_total": round(100.0 * n_split / total_n, 2),
            "unique_groups": len(split_groups[split]),
            "per_class": class_breakdown,
        }

    return {
        "total_images": total_n,
        "total_unique_groups": sum(len(split_groups[s]) for s in VALID_SPLITS),
        "splits": per_split_summary,
        "max_class_percentage_deviation": round(max_abs_pct_deviation, 2),
        "missing_classes_by_split": missing_classes_by_split,
        "cross_split_exact_phash_collisions": cross_split_exact_phash_collisions,
        "cross_split_exact_dhash_collisions": cross_split_exact_dhash_collisions,
    }


def assert_external_isolation(
    internal_records: Iterable[dict[str, Any]],
    external_ids: set[str],
    external_sha256s: set[str] | None = None,
    external_dhashes: set[str] | None = None,
) -> None:
    """Ensure external validation sets (IDRiD, Messidor-2) do not overlap internal splits."""
    internal_ids = {str(r["id_code"]) for r in internal_records}
    id_overlap = internal_ids & set(external_ids)
    if id_overlap:
        raise ValueError(
            f"External dataset shares id_code(s) with internal splits: {sorted(id_overlap)[:5]}"
        )

    if external_sha256s is not None:
        internal_shas = {str(r["sha256"]) for r in internal_records if "sha256" in r}
        sha_overlap = internal_shas & set(external_sha256s)
        if sha_overlap:
            raise ValueError(
                f"External dataset shares exact SHA-256 hash(es) with internal splits: "
                f"{sorted(sha_overlap)[:5]}"
            )

    if external_dhashes is not None:
        internal_dhashes = {str(r["dhash"]) for r in internal_records if "dhash" in r}
        dhash_overlap = internal_dhashes & set(external_dhashes)
        if dhash_overlap:
            raise ValueError(
                f"External dataset shares exact dHash(es) with internal splits: "
                f"{sorted(dhash_overlap)[:5]}"
            )


def compute_train_class_weights(
    records: list[dict[str, Any]],
    num_classes: int = 5,
    strict_train_only: bool = True,
    mode: str = "inverse",
) -> dict[int, float]:
    """Compute class weights from training rows ONLY.

    Modes:
        - ``"inverse"`` (Baseline V1):
          ``raw_weight[c] = N_train / (num_classes * count[c])``
        - ``"inverse_sqrt"`` (Experiment E1 tempered weighting):
          ``raw_weight[c] = sqrt(N_train / (num_classes * count[c]))``

    In both modes, weights are normalized so the mean weight across all
    ``num_classes`` equals ``1.0``.

    Raises:
        ValueError: If ``records`` is empty, ``mode`` is unsupported, contains
            any non-train row when ``strict_train_only=True``, or is missing
            any of the ``num_classes``.
    """
    if mode not in {"inverse", "inverse_sqrt"}:
        raise ValueError(
            f"Unsupported class weight mode '{mode}'. Expected 'inverse' or 'inverse_sqrt'."
        )

    if not records:
        raise ValueError("Cannot compute class weights from an empty training split.")

    if strict_train_only:
        non_train = [r.get("id_code") for r in records if r.get("split") != "train"]
        if non_train:
            raise ValueError(
                "Class weights must be computed strictly from training split records only; "
                f"received {len(non_train)} non-train record(s), e.g. {non_train[:3]}."
            )

    train_records = [r for r in records if r.get("split") == "train"]
    counts = Counter(int(r["diagnosis"]) for r in train_records)
    missing = [c for c in range(num_classes) if counts.get(c, 0) == 0]
    if missing:
        raise ValueError(
            f"Training split is missing class(es) {missing}; cannot compute balanced weights."
        )

    total = len(train_records)
    if mode == "inverse_sqrt":
        raw_weights = {c: float(np.sqrt(total / (num_classes * counts[c]))) for c in range(num_classes)}
    else:
        raw_weights = {c: total / (num_classes * counts[c]) for c in range(num_classes)}
    mean_weight = sum(raw_weights.values()) / num_classes
    return {c: round(raw_weights[c] / mean_weight, 6) for c in range(num_classes)}


def compute_train_channel_stats(
    records: list[dict[str, Any]],
    image_loader: Callable[[dict[str, Any]], np.ndarray],
    strict_train_only: bool = True,
) -> dict[str, Any]:
    """Compute per-channel RGB mean and std in [0.0, 1.0] strictly from training rows."""
    if not records:
        raise ValueError("Cannot compute channel stats from an empty training split.")

    if strict_train_only:
        non_train = [r.get("id_code") for r in records if r.get("split") != "train"]
        if non_train:
            raise ValueError(
                "Normalization stats must be computed strictly from training split records only; "
                f"received {len(non_train)} non-train record(s), e.g. {non_train[:3]}."
            )

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    num_images = 0

    for rec in records:
        if rec.get("split") != "train":
            continue
        img = image_loader(rec)
        if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(
                f"image_loader must return an (H, W, 3) RGB array; got shape {getattr(img, 'shape', None)}"
            )
        arr = img.astype(np.float64) / 255.0
        pixels = arr.reshape(-1, 3)
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += np.square(pixels).sum(axis=0)
        total_pixels += pixels.shape[0]
        num_images += 1

    if total_pixels == 0:
        raise ValueError("No training pixels were processed while computing channel stats.")

    mean = channel_sum / total_pixels
    variance = np.maximum(channel_sq_sum / total_pixels - np.square(mean), 0.0)
    std = np.sqrt(variance)

    return {
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "num_images": num_images,
        "num_pixels_per_channel": int(total_pixels),
        "space": "RGB [0, 1]",
    }
