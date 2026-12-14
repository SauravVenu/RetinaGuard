"""Synthetic-dataset pytest suite for leakage-resistant splits and isolation checks.

Verifies duplicate-group-aware stratified splitting, zero boundary leakage,
external dataset isolation, train-only class weights and RGB normalization stats,
greedy fallback honesty reporting, and Colab notebook syntax — zero APTOS dependency.
"""

from __future__ import annotations

import ast
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.preprocessing.fundus import PreprocessingConfig
from ml.preprocessing.isolation import (
    assert_external_isolation,
    assert_no_split_leakage,
    compute_train_channel_stats,
    compute_train_class_weights,
)
from ml.preprocessing.splits import (
    SplitConfig,
    assign_stratified_group_splits,
    build_duplicate_groups,
    create_leakage_resistant_splits,
    load_split_config,
    save_split_manifests,
)


def _make_synthetic_fundus_png(
    seed: int,
    size: tuple[int, int] = (160, 120),
    brightness_delta: int = 0,
) -> bytes:
    """Render a deterministic synthetic fundus PNG with unique geometric landmarks."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx, cy = w // 2, h // 2
    radius = min(w, h) // 2 - 8
    base_r = int(np.clip(140 + rng.integers(-30, 30) + brightness_delta, 30, 235))
    base_g = int(np.clip(85 + rng.integers(-25, 25) + brightness_delta, 20, 220))
    base_b = int(np.clip(45 + rng.integers(-15, 15) + brightness_delta, 10, 200))
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(base_r, base_g, base_b))

    # Add distinct bright optic disc and dark vessel chords so unrelated seeds have large dHash distance.
    dx = cx + int(rng.integers(-radius // 2, radius // 2))
    dy = cy + int(rng.integers(-radius // 2, radius // 2))
    dr = max(6, radius // 5)
    draw.ellipse((dx - dr, dy - dr, dx + dr, dy + dr), fill=(240, 220, 160))
    for _ in range(6):
        x1 = cx + int(rng.integers(-radius // 2, radius // 2))
        y1 = cy + int(rng.integers(-radius // 2, radius // 2))
        x2 = cx + int(rng.integers(-radius // 2, radius // 2))
        y2 = cy + int(rng.integers(-radius // 2, radius // 2))
        draw.line((x1, y1, x2, y2), fill=(35, 15, 10), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_aptos_zip(zip_path: Path) -> None:
    """Create a 65-image synthetic APTOS ZIP across all 5 grades with exact & near duplicates."""
    rows = ["id_code,diagnosis"]
    # Class imbalance intentionally mimics APTOS (grade 0 most common, grade 3 rarest).
    counts_by_grade = {0: 20, 1: 10, 2: 15, 3: 8, 4: 10}
    seed_counter = 1000

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("aptos2019/test.csv", "id_code\ntest_a\ntest_b\n")

        for grade, n_items in counts_by_grade.items():
            for idx in range(n_items):
                img_id = f"g{grade}_{idx:02d}"
                seed_counter += 1
                raw = _make_synthetic_fundus_png(seed=seed_counter)
                rows.append(f"{img_id},{grade}")
                zf.writestr(f"aptos2019/train_images/{img_id}.png", raw)

                # Inject an exact byte duplicate and a near-duplicate pair for idx == 0.
                if idx == 0:
                    exact_id = f"g{grade}_exactdup"
                    rows.append(f"{exact_id},{grade}")
                    zf.writestr(f"aptos2019/train_images/{exact_id}.png", raw)

                    near_id = f"g{grade}_neardup"
                    near_raw = _make_synthetic_fundus_png(seed=seed_counter, brightness_delta=10)
                    rows.append(f"{near_id},{grade}")
                    zf.writestr(f"aptos2019/train_images/{near_id}.png", near_raw)

        zf.writestr("aptos2019/train.csv", "\n".join(rows) + "\n")


def test_build_duplicate_groups_is_deterministic_and_unions_exact_and_near() -> None:
    shas = {"a": "sha1", "b": "sha1", "c": "sha2", "d": "sha3"}
    # b and c are near-duplicates (Hamming distance 1), a and b share sha1 -> {a, b, c} merged.
    dhashes = {"a": 0x0000, "b": 0x0000, "c": 0x0001, "d": 0xFFFF}

    groups_forward = build_duplicate_groups(shas, dhashes, max_hamming_distance=2)
    groups_reversed = build_duplicate_groups(
        dict(reversed(list(shas.items()))),
        dict(reversed(list(dhashes.items()))),
        max_hamming_distance=2,
    )
    assert groups_forward == groups_reversed
    assert groups_forward["a"] == groups_forward["b"] == groups_forward["c"] == "grp_a"
    assert groups_forward["d"] == "grp_d"


def test_build_duplicate_groups_rejects_transitive_hash_chains() -> None:
    # a-b and b-c are each within distance 1, but a-c is distance 2.
    # Complete-linkage grouping must not merge all three through b.
    shas = {"a": "sha_a", "b": "sha_b", "c": "sha_c"}
    dhashes = {"a": 0b000, "b": 0b001, "c": 0b011}
    groups = build_duplicate_groups(shas, dhashes, max_hamming_distance=1)
    assert groups["a"] == groups["b"]
    assert groups["c"] != groups["a"]


def test_create_leakage_resistant_splits_keeps_duplicate_groups_together(tmp_path: Path) -> None:
    zip_path = tmp_path / "aptos_synth.zip"
    _build_synthetic_aptos_zip(zip_path)

    split_cfg = load_split_config("configs/splits.yaml")
    prep_cfg = PreprocessingConfig(target_size=64)  # Small target for fast local test

    records_run1, summary_run1 = create_leakage_resistant_splits(
        source_path=zip_path,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
    )
    records_run2, _ = create_leakage_resistant_splits(
        source_path=zip_path,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
    )

    # Reproducibility: identical seed produces identical split assignments.
    map1 = {r["id_code"]: (r["split"], r["dup_group_id"]) for r in records_run1}
    map2 = {r["id_code"]: (r["split"], r["dup_group_id"]) for r in records_run2}
    assert map1 == map2

    # Every injected exact + near duplicate trio must stay in the exact same split.
    for grade in range(5):
        base_split, base_group = map1[f"g{grade}_00"]
        exact_split, exact_group = map1[f"g{grade}_exactdup"]
        near_split, near_group = map1[f"g{grade}_neardup"]
        assert base_group == exact_group == near_group
        assert base_split == exact_split == near_split

    # Train-only class weights reflect class imbalance (grade 0 weight < grade 3 weight) & mean == 1.0.
    weights = {int(k): v for k, v in summary_run1["train_only_class_weights"].items()}
    assert len(weights) == 5
    assert weights[0] < weights[3]
    assert np.isclose(np.mean(list(weights.values())), 1.0, atol=1e-4)

    # Train-only RGB channel stats match train split count only (never val/test).
    train_count = summary_run1["isolation_summary"]["splits"]["train"]["count"]
    stats = summary_run1["train_only_channel_stats"]
    assert stats is not None
    assert stats["num_images"] == train_count
    assert len(stats["mean"]) == 3 and len(stats["std"]) == 3
    assert all(0.0 <= m <= 1.0 for m in stats["mean"])
    assert all(0.0 <= s <= 1.0 for s in stats["std"])

    # Verify manifest saving writes all expected files cleanly.
    saved = save_split_manifests(records_run1, summary_run1, output_dir=tmp_path / "manifests")
    for key in ("all_splits_csv", "train_csv", "val_csv", "test_csv", "split_summary_json"):
        assert saved[key].exists()
        assert saved[key].stat().st_size > 0


def test_isolation_assertions_fail_loudly_on_leakage_and_external_overlap() -> None:
    base_records = [
        {"id_code": "t1", "diagnosis": 0, "sha256": "s1", "dhash": "h1", "dup_group_id": "g1", "split": "train"},
        {"id_code": "v1", "diagnosis": 1, "sha256": "s2", "dhash": "h2", "dup_group_id": "g2", "split": "val"},
        {"id_code": "e1", "diagnosis": 2, "sha256": "s3", "dhash": "h3", "dup_group_id": "g3", "split": "test"},
    ]
    assert_no_split_leakage(base_records)

    # Group leakage between train and test must raise ValueError.
    leaked_group = list(base_records) + [
        {"id_code": "e2", "diagnosis": 0, "sha256": "s4", "dhash": "h4", "dup_group_id": "g1", "split": "test"}
    ]
    with pytest.raises(ValueError, match="Duplicate-group leakage"):
        assert_no_split_leakage(leaked_group)

    # Exact SHA-256 leakage across splits must raise ValueError.
    leaked_sha = list(base_records) + [
        {"id_code": "e3", "diagnosis": 0, "sha256": "s1", "dhash": "h5", "dup_group_id": "g5", "split": "test"}
    ]
    with pytest.raises(ValueError, match="Exact SHA-256 image leakage"):
        assert_no_split_leakage(leaked_sha)

    # External validation overlap checks (IDRiD / Messidor-2 isolation).
    assert_external_isolation(base_records, external_ids={"idrid_01"}, external_sha256s={"ext_sha"})
    with pytest.raises(ValueError, match="External dataset shares id_code"):
        assert_external_isolation(base_records, external_ids={"t1"})
    with pytest.raises(ValueError, match="External dataset shares exact SHA-256"):
        assert_external_isolation(base_records, external_ids={"idrid_02"}, external_sha256s={"s3"})


def test_train_only_weights_and_stats_reject_val_or_test_records() -> None:
    mixed_records = [
        {"id_code": "tr0", "diagnosis": 0, "split": "train"},
        {"id_code": "va1", "diagnosis": 1, "split": "val"},
    ]
    with pytest.raises(ValueError, match="strictly from training split"):
        compute_train_class_weights(mixed_records, strict_train_only=True)

    dummy_loader = lambda rec: np.full((16, 16, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError, match="strictly from training split"):
        compute_train_channel_stats(mixed_records, image_loader=dummy_loader, strict_train_only=True)


def test_greedy_fallback_and_limitations_when_groups_prevent_perfect_stratification() -> None:
    # Only 4 distinct groups across 5 classes -> impossible for every split to get all 5 classes;
    # pipeline must keep groups intact and honestly document the stratification limitation.
    tiny_records = [
        {"id_code": "a1", "diagnosis": 0, "sha256": "sa1", "dhash": "ha1", "dup_group_id": "grp_a"},
        {"id_code": "a2", "diagnosis": 0, "sha256": "sa2", "dhash": "ha2", "dup_group_id": "grp_a"},
        {"id_code": "b1", "diagnosis": 1, "sha256": "sb1", "dhash": "hb1", "dup_group_id": "grp_b"},
        {"id_code": "c1", "diagnosis": 2, "sha256": "sc1", "dhash": "hc1", "dup_group_id": "grp_c"},
        {"id_code": "d1", "diagnosis": 3, "sha256": "sd1", "dhash": "hd1", "dup_group_id": "grp_d"},
    ]
    assigned, meta = assign_stratified_group_splits(tiny_records, seed=42)
    by_id = {r["id_code"]: r["split"] for r in assigned}
    assert by_id["a1"] == by_id["a2"]
    assert len(meta["stratification_limitations"]) >= 2
    assert any("patient identifiers" in msg for msg in meta["stratification_limitations"])


def test_colab_splits_notebook_structure_and_python_syntax() -> None:
    nb_path = Path("notebooks/02_aptos_splits_and_preprocessing.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4

    combined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "drive.mount" in combined
    assert "create_leakage_resistant_splits" in combined
    assert "preprocess_fundus_image" in combined
    assert "assess_image_quality" in combined

    for idx, cell in enumerate(code_cells):
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in notebook code cell {idx}: {exc}")
