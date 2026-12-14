"""Reusable APTOS 2019 dataset audit utilities.

Supports inspecting an existing APTOS ZIP archive directly (without re-downloading
or extracting GBs of images to disk) as well as an already-extracted directory.

Scientific & safety notes:
- Public APTOS 2019 competition test labels are unavailable; internal
  train/validation/test splits must come strictly from labelled ``train.csv``.
- APTOS 2019 does not include patient identifiers; exact/near-duplicate grouping
  reduces leakage risk but must NOT be described as patient-level splitting.
- Never save outputs inside Git-tracked source folders; default output is
  gitignored ``artifacts/audit/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

# Use a non-interactive backend in headless CLI/test runs, but preserve
# Jupyter/Colab inline backends so notebook plt.show() cells (e.g. Cells 5 & 8) render.
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DR_GRADE_LABELS: dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

VALID_GRADES: frozenset[int] = frozenset(DR_GRADE_LABELS.keys())
IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg")

# 8-bit popcount lookup table used for fast vectorized Hamming distance checks.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class AuditConfig:
    """Configuration parameters controlling the APTOS dataset audit."""

    near_dup_hamming_threshold: int = 4
    dhash_size: int = 8
    samples_per_class: int = 4
    seed: int = 42
    max_images: int | None = None


class _DatasetReader:
    """Unified read-only interface over either a ZIP archive or a directory."""

    def __init__(self, source_path: str | Path) -> None:
        self.source_path = Path(source_path)
        if not self.source_path.exists():
            raise FileNotFoundError(f"APTOS dataset source not found: {self.source_path}")

        self.is_zip = self.source_path.is_file() and self.source_path.suffix.lower() == ".zip"
        if not self.is_zip and not self.source_path.is_dir():
            raise ValueError(
                f"Source must be an existing .zip archive or directory, got: {self.source_path}"
            )

        self._zf: zipfile.ZipFile | None = None
        self._entries: dict[str, str] = {}  # normalized posix path -> raw member/path

    def __enter__(self) -> "_DatasetReader":
        if self.is_zip:
            self._zf = zipfile.ZipFile(self.source_path, "r")
            for info in self._zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/").lstrip("./")
                self._entries[norm] = info.filename
        else:
            for root, _, files in os.walk(self.source_path):
                for fname in files:
                    full = Path(root) / fname
                    rel = full.relative_to(self.source_path).as_posix()
                    self._entries[rel] = str(full)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    @property
    def entries(self) -> list[str]:
        return sorted(self._entries.keys())

    def read_bytes(self, normalized_path: str) -> bytes:
        raw_ref = self._entries[normalized_path]
        if self.is_zip:
            assert self._zf is not None
            return self._zf.read(raw_ref)
        return Path(raw_ref).read_bytes()

    def archive_summary(self) -> dict[str, Any]:
        """Summarize archive or directory inventory without extracting files."""
        ext_counts = Counter(Path(p).suffix.lower() or "<no_ext>" for p in self._entries)
        top_levels = Counter(p.split("/", 1)[0] for p in self._entries)
        if self.is_zip:
            assert self._zf is not None
            infos = [i for i in self._zf.infolist() if not i.is_dir()]
            compressed_bytes = sum(i.compress_size for i in infos)
            uncompressed_bytes = sum(i.file_size for i in infos)
            return {
                "source_type": "zip",
                "source_path": str(self.source_path),
                "total_files": len(infos),
                "compressed_mb": round(compressed_bytes / (1024 * 1024), 2),
                "uncompressed_mb": round(uncompressed_bytes / (1024 * 1024), 2),
                "top_level_entries": dict(sorted(top_levels.items())),
                "extension_counts": dict(sorted(ext_counts.items())),
            }
        total_bytes = sum(Path(ref).stat().st_size for ref in self._entries.values())
        return {
            "source_type": "directory",
            "source_path": str(self.source_path),
            "total_files": len(self._entries),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "top_level_entries": dict(sorted(top_levels.items())),
            "extension_counts": dict(sorted(ext_counts.items())),
        }

    def find_csv(self, filename: str) -> str | None:
        """Locate a CSV file (e.g., train.csv or test.csv) at root or nested folder."""
        target = filename.lower()
        matches = [
            p
            for p in self.entries
            if Path(p).name.lower() == target and "__MACOSX" not in p.split("/")
        ]
        if not matches:
            return None
        # Prefer the shallowest path (closest to archive root).
        matches.sort(key=lambda p: (p.count("/"), len(p)))
        return matches[0]

    def index_train_images(self) -> dict[str, str]:
        """Map image stem (`id_code`) -> normalized entry path for training images.

        Prefers entries inside a directory named `train_images`; falls back to
        non-test image files if the archive uses a custom flat layout.
        """
        candidates = [
            p
            for p in self.entries
            if Path(p).suffix.lower() in IMAGE_EXTENSIONS
            and "__MACOSX" not in p.split("/")
        ]
        train_dir_candidates = [
            p
            for p in candidates
            if any(part.lower() == "train_images" for part in Path(p).parts[:-1])
        ]
        selected = train_dir_candidates if train_dir_candidates else [
            p
            for p in candidates
            if not any(part.lower() == "test_images" for part in Path(p).parts[:-1])
        ]

        index: dict[str, str] = {}
        for path in selected:
            stem = Path(path).stem
            # Deterministic preference if multiple extensions share a stem.
            if stem not in index:
                index[stem] = path
        return index


def _inspect_test_csv(reader: _DatasetReader) -> dict[str, Any]:
    """Inspect competition test.csv (if present) to verify label availability."""
    test_csv_entry = reader.find_csv("test.csv")
    if test_csv_entry is None:
        return {"found": False, "has_diagnosis_labels": False}

    text = reader.read_bytes(test_csv_entry).decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    fieldnames = list(rows[0].keys()) if rows else []
    has_labels = "diagnosis" in [c.strip().lower() for c in fieldnames]
    return {
        "found": True,
        "entry_path": test_csv_entry,
        "row_count": len(rows),
        "columns": fieldnames,
        "has_diagnosis_labels": has_labels,
        "note": (
            "Competition test.csv has no ground-truth diagnosis labels; "
            "internal train/val/test splits must come strictly from train.csv."
            if not has_labels
            else "diagnosis column detected in test.csv."
        ),
    }


def validate_train_csv(csv_bytes: bytes) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse and validate APTOS ``train.csv`` bytes.

    Returns:
        valid_records: Deduplicated list of dicts with ``id_code`` (str) and
            ``diagnosis`` (int in 0..4).
        validation_report: Counts of total rows, missing IDs, missing labels,
            invalid labels, duplicate IDs, columns, and patient-ID column check.
    """
    text = csv_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    normalized_cols = {c.strip().lower(): c for c in columns}

    if "id_code" not in normalized_cols or "diagnosis" not in normalized_cols:
        raise ValueError(
            f"train.csv must contain 'id_code' and 'diagnosis' columns; found {columns}"
        )

    id_col = normalized_cols["id_code"]
    diag_col = normalized_cols["diagnosis"]
    patient_like_cols = [
        c for c in columns if any(tok in c.lower() for tok in ("patient", "subject", "eye"))
    ]

    total_rows = 0
    missing_id_rows = 0
    missing_label_rows = 0
    invalid_label_rows: list[dict[str, Any]] = []
    duplicate_id_rows: list[str] = []
    seen_ids: set[str] = set()
    valid_records: list[dict[str, Any]] = []

    for row_idx, row in enumerate(reader, start=2):
        total_rows += 1
        raw_id = (row.get(id_col) or "").strip()
        raw_diag = (row.get(diag_col) or "").strip()

        if not raw_id:
            missing_id_rows += 1
            continue
        if raw_id in seen_ids:
            duplicate_id_rows.append(raw_id)
            continue
        seen_ids.add(raw_id)

        if raw_diag == "" or raw_diag.lower() in {"na", "nan", "null", "none"}:
            missing_label_rows += 1
            continue

        try:
            grade_float = float(raw_diag)
            grade = int(grade_float)
            if grade != grade_float or grade not in VALID_GRADES:
                raise ValueError("out of valid ICDR range 0..4")
        except ValueError:
            invalid_label_rows.append({"row": row_idx, "id_code": raw_id, "raw_diagnosis": raw_diag})
            continue

        valid_records.append({"id_code": raw_id, "diagnosis": grade})

    validation_report = {
        "columns": columns,
        "has_patient_id_column": len(patient_like_cols) > 0,
        "patient_like_columns": patient_like_cols,
        "total_rows": total_rows,
        "valid_labelled_rows": len(valid_records),
        "missing_id_rows": missing_id_rows,
        "missing_label_rows": missing_label_rows,
        "invalid_label_count": len(invalid_label_rows),
        "invalid_label_examples": invalid_label_rows[:20],
        "duplicate_id_count": len(duplicate_id_rows),
        "duplicate_id_examples": duplicate_id_rows[:20],
    }
    return valid_records, validation_report


def analyze_class_distribution(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summarize DR severity class counts, percentages, and imbalance ratio."""
    counts = Counter(int(r["diagnosis"]) for r in records)
    total = sum(counts.values())
    per_class: list[dict[str, Any]] = []
    for grade in sorted(VALID_GRADES):
        count = counts.get(grade, 0)
        pct = round((100.0 * count / total), 2) if total > 0 else 0.0
        per_class.append(
            {
                "grade": grade,
                "label": DR_GRADE_LABELS[grade],
                "count": count,
                "percentage": pct,
            }
        )

    non_zero_counts = [item["count"] for item in per_class if item["count"] > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 2)
        if len(non_zero_counts) >= 2
        else None
    )
    missing_classes = [item["grade"] for item in per_class if item["count"] == 0]
    return {
        "total_labelled": total,
        "per_class": per_class,
        "majority_to_minority_ratio": imbalance_ratio,
        "missing_classes": missing_classes,
    }


def compute_dhash_int(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a deterministic 64-bit perceptual difference hash (dHash).

    Resizes the image to ``(hash_size + 1, hash_size)`` grayscale and compares
    horizontally adjacent pixels. Fast across thousands of fundus images and
    tolerant to minor re-encoding or illumination shifts.
    """
    gray = ImageOps.grayscale(image).resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming_distance_int(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def find_near_duplicate_groups(
    id_to_dhash: dict[str, int],
    max_hamming_distance: int = 4,
) -> list[list[str]]:
    """Cluster near-duplicate images using vectorized Hamming distance + Union-Find.

    Returns sorted groups (each group has >= 2 `id_code` members).
    """
    ids = sorted(id_to_dhash.keys())
    n = len(ids)
    if n < 2:
        return []

    hashes = np.array([id_to_dhash[i] for i in ids], dtype=np.uint64)
    # Split each 64-bit hash into 8 bytes for fast NumPy XOR + LUT popcount.
    hash_bytes = hashes.view(np.uint8).reshape(n, 8)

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

    for i in range(n - 1):
        xor_bytes = np.bitwise_xor(hash_bytes[i + 1 :], hash_bytes[i])
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
        matches = np.nonzero(dists <= max_hamming_distance)[0]
        for offset in matches:
            union(i, i + 1 + int(offset))

    clusters: dict[int, list[str]] = defaultdict(list)
    for idx, img_id in enumerate(ids):
        clusters[find(idx)].append(img_id)

    groups = [sorted(members) for members in clusters.values() if len(members) >= 2]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def _plot_class_distribution(class_dist: dict[str, Any], output_path: Path) -> None:
    """Save DR severity grade distribution bar chart."""
    per_class = class_dist["per_class"]
    labels = [f"{c['grade']}: {c['label']}" for c in per_class]
    counts = [c["count"] for c in per_class]
    pcts = [c["percentage"] for c in per_class]

    colors = ["#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51"]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    bars = ax.bar(labels, counts, color=colors, edgecolor="#222222", linewidth=0.7)

    max_count = max(counts) if counts else 1
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_count * 0.015,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ratio = class_dist.get("majority_to_minority_ratio")
    ratio_text = f" | Imbalance ratio: {ratio}x" if ratio is not None else ""
    ax.set_title(
        f"APTOS 2019 Labelled Training Class Distribution (n={class_dist['total_labelled']}{ratio_text})",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max_count * 1.18 if max_count > 0 else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.xticks(rotation=12, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_dimension_distribution(
    dimension_counts: list[dict[str, Any]], output_path: Path, top_k: int = 12
) -> None:
    """Save horizontal bar chart of the most common image resolutions."""
    top_items = dimension_counts[:top_k]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.42 * max(len(top_items), 1) + 1.5)), dpi=140)

    if top_items:
        labels = [item["resolution"] for item in reversed(top_items)]
        counts = [item["count"] for item in reversed(top_items)]
        bars = ax.barh(labels, counts, color="#457b9d", edgecolor="#1d3557", linewidth=0.6)
        max_c = max(counts)
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_width() + max_c * 0.015,
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
            )
        ax.set_xlim(0, max_c * 1.15)
    else:
        ax.text(0.5, 0.5, "No readable images found", ha="center", va="center")

    ax.set_title("APTOS 2019 Top Image Resolutions (Width x Height)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Images")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_representative_samples(
    samples_by_grade: dict[int, list[tuple[str, str, Image.Image]]],
    samples_per_class: int,
    output_path: Path,
) -> None:
    """Save a 5 x K grid showing representative samples for DR grades 0-4."""
    rows = 5
    cols = max(1, samples_per_class)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0), dpi=130)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for grade in range(rows):
        grade_samples = samples_by_grade.get(grade, [])
        for col in range(cols):
            ax = axes[grade, col]
            ax.axis("off")
            if col < len(grade_samples):
                img_id, res_str, pil_img = grade_samples[col]
                ax.imshow(pil_img)
                ax.set_title(
                    f"G{grade}: {DR_GRADE_LABELS[grade]}\n{img_id} ({res_str})",
                    fontsize=8,
                )
            elif col == 0:
                ax.text(
                    0.5,
                    0.5,
                    f"G{grade}: {DR_GRADE_LABELS[grade]}\n(no readable samples)",
                    ha="center",
                    va="center",
                    fontsize=9,
                )

    fig.suptitle(
        "APTOS 2019 Representative Samples by DR Severity Grade (0-4)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_aptos_audit(
    source_path: str | Path,
    output_dir: str | Path = "artifacts/audit",
    config: AuditConfig | None = None,
    write_charts: bool = True,
) -> dict[str, Any]:
    """Execute the complete APTOS 2019 dataset audit and save charts + JSON report.

    Args:
        source_path: Path to an existing APTOS `.zip` archive or extracted folder.
        output_dir: Directory for generated report JSON and PNG charts (should stay
            under gitignored `artifacts/` or Google Drive, never tracked in Git).
        config: Optional `AuditConfig` tuning duplicate threshold and sample grid.

    Returns:
        Dictionary containing the full audit report and paths to saved artifacts.
    """
    cfg = config or AuditConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)

    with _DatasetReader(source_path) as reader:
        archive_info = reader.archive_summary()
        test_csv_info = _inspect_test_csv(reader)
        train_csv_entry = reader.find_csv("train.csv")
        if train_csv_entry is None:
            raise FileNotFoundError(f"train.csv not found inside source: {source_path}")

        valid_records, csv_validation = validate_train_csv(reader.read_bytes(train_csv_entry))
        if cfg.max_images is not None:
            valid_records = valid_records[: cfg.max_images]

        class_dist = analyze_class_distribution(valid_records)
        image_index = reader.index_train_images()

        labelled_ids = {r["id_code"] for r in valid_records}
        id_to_grade = {r["id_code"]: int(r["diagnosis"]) for r in valid_records}
        missing_images = sorted(i for i in labelled_ids if i not in image_index)
        orphan_images = sorted(i for i in image_index.keys() if i not in labelled_ids)

        corrupted_images: list[dict[str, str]] = []
        dimension_counter: Counter[tuple[int, int]] = Counter()
        mode_counter: Counter[str] = Counter()
        widths: list[int] = []
        heights: list[int] = []
        sha256_groups: dict[str, list[str]] = defaultdict(list)
        id_to_dhash: dict[str, int] = {}
        readable_by_grade: dict[int, list[tuple[str, str]]] = defaultdict(list)

        for record in valid_records:
            img_id = record["id_code"]
            entry_path = image_index.get(img_id)
            if entry_path is None:
                continue

            raw_bytes = reader.read_bytes(entry_path)
            sha256_groups[hashlib.sha256(raw_bytes).hexdigest()].append(img_id)

            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()  # Force full decode to detect truncated/corrupted payloads.
                    w, h = img.size
                    mode = img.mode
                    dhash_val = compute_dhash_int(img, hash_size=cfg.dhash_size)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted_images.append({"id_code": img_id, "entry_path": entry_path, "error": str(exc)})
                continue

            dimension_counter[(w, h)] += 1
            mode_counter[mode] += 1
            widths.append(w)
            heights.append(h)
            id_to_dhash[img_id] = dhash_val
            readable_by_grade[record["diagnosis"]].append((img_id, f"{w}x{h}"))

        # Select reproducible representative samples per grade for visualization.
        samples_by_grade: dict[int, list[tuple[str, str, Image.Image]]] = {}
        for grade in sorted(VALID_GRADES):
            candidates = list(readable_by_grade.get(grade, []))
            rng.shuffle(candidates)
            chosen: list[tuple[str, str, Image.Image]] = []
            for img_id, res_str in candidates[: cfg.samples_per_class]:
                raw_bytes = reader.read_bytes(image_index[img_id])
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    thumb = img.convert("RGB")
                    thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
                    chosen.append((img_id, res_str, thumb.copy()))
            samples_by_grade[grade] = chosen

    # Exact duplicate analysis
    exact_dup_groups_raw = [
        sorted(members) for members in sha256_groups.values() if len(members) >= 2
    ]
    exact_dup_groups_raw.sort(key=lambda g: (-len(g), g[0]))
    exact_dup_details = [
        {
            "size": len(group),
            "id_codes": group,
            "grades": [id_to_grade[i] for i in group],
            "has_label_conflict": len({id_to_grade[i] for i in group}) > 1,
        }
        for group in exact_dup_groups_raw
    ]

    # Near-duplicate analysis (dHash + Union-Find)
    near_dup_groups_raw = find_near_duplicate_groups(
        id_to_dhash, max_hamming_distance=cfg.near_dup_hamming_threshold
    )
    near_dup_details = [
        {
            "size": len(group),
            "id_codes": group,
            "grades": [id_to_grade[i] for i in group],
            "has_label_conflict": len({id_to_grade[i] for i in group}) > 1,
        }
        for group in near_dup_groups_raw
    ]

    dimension_summary = [
        {"resolution": f"{w}x{h}", "width": w, "height": h, "count": count}
        for (w, h), count in dimension_counter.most_common()
    ]

    class_chart_path = out_dir / "class_distribution.png"
    dim_chart_path = out_dir / "dimension_distribution.png"
    sample_grid_path = out_dir / "sample_grid.png"
    report_json_path = out_dir / "audit_report.json"

    if write_charts:
        _plot_class_distribution(class_dist, class_chart_path)
        _plot_dimension_distribution(dimension_summary, dim_chart_path)
        _plot_representative_samples(samples_by_grade, cfg.samples_per_class, sample_grid_path)

    report: dict[str, Any] = {
        "archive": archive_info,
        "train_csv_entry": train_csv_entry,
        "test_csv": test_csv_info,
        "csv_validation": csv_validation,
        "class_distribution": class_dist,
        "image_integrity": {
            "labelled_rows_checked": len(valid_records),
            "indexed_train_images": len(image_index),
            "readable_images": len(id_to_dhash),
            "missing_image_count": len(missing_images),
            "missing_image_examples": missing_images[:20],
            "orphan_image_count": len(orphan_images),
            "orphan_image_examples": orphan_images[:20],
            "corrupted_image_count": len(corrupted_images),
            "corrupted_images": corrupted_images[:20],
        },
        "image_properties": {
            "unique_resolutions_count": len(dimension_summary),
            "top_resolutions": dimension_summary[:15],
            "width_min": min(widths) if widths else None,
            "width_max": max(widths) if widths else None,
            "height_min": min(heights) if heights else None,
            "height_max": max(heights) if heights else None,
            "modes": dict(sorted(mode_counter.items())),
        },
        "duplicates": {
            "note": (
                "APTOS 2019 does not provide patient identifiers. Grouping exact and "
                "near-duplicate images helps prevent duplicate leakage across splits, "
                "but does NOT guarantee true patient-level separation."
            ),
            "near_dup_hamming_threshold": cfg.near_dup_hamming_threshold,
            "exact_duplicate_group_count": len(exact_dup_details),
            "exact_duplicate_image_count": sum(g["size"] for g in exact_dup_details),
            "exact_duplicate_label_conflict_groups": sum(
                1 for g in exact_dup_details if g["has_label_conflict"]
            ),
            "exact_duplicate_groups_sample": exact_dup_details[:20],
            "near_duplicate_group_count": len(near_dup_details),
            "near_duplicate_image_count": sum(g["size"] for g in near_dup_details),
            "near_duplicate_label_conflict_groups": sum(
                1 for g in near_dup_details if g["has_label_conflict"]
            ),
            "near_duplicate_groups_sample": near_dup_details[:20],
        },
        "artifacts": {
            "report_json": str(report_json_path),
            "class_distribution_chart": str(class_chart_path),
            "dimension_distribution_chart": str(dim_chart_path),
            "sample_grid_chart": str(sample_grid_path),
        },
    }

    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit an existing APTOS 2019 ZIP archive or extracted directory."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to existing APTOS 2019 .zip archive or extracted directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/audit",
        help="Directory to write audit_report.json and PNG charts (default: artifacts/audit).",
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=4,
        help="Max 64-bit dHash Hamming distance for near-duplicate grouping (default: 4).",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=4,
        help="Representative sample images per DR grade in sample_grid.png (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample image selection (default: 42).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images audited (useful for quick smoke tests).",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    cfg = AuditConfig(
        near_dup_hamming_threshold=args.hamming_threshold,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        max_images=args.max_images,
    )
    report = run_aptos_audit(source_path=args.source, output_dir=args.output_dir, config=cfg)
    print(json.dumps({
        "archive": report["archive"],
        "csv_validation": report["csv_validation"],
        "class_distribution": report["class_distribution"],
        "image_integrity": report["image_integrity"],
        "duplicates_summary": {
            "exact_groups": report["duplicates"]["exact_duplicate_group_count"],
            "exact_conflicts": report["duplicates"]["exact_duplicate_label_conflict_groups"],
            "near_groups": report["duplicates"]["near_duplicate_group_count"],
            "near_conflicts": report["duplicates"]["near_duplicate_label_conflict_groups"],
        },
        "artifacts": report["artifacts"],
    }, indent=2))


if __name__ == "__main__":
    main()
