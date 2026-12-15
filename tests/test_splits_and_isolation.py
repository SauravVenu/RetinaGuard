"""Synthetic-dataset pytest suite for leakage-resistant splits, accounting, and ID manifests.

Verifies two-stage verified duplicate-group-aware stratified splitting,
row-accounting reconciliation (including missing/corrupted rows), zero boundary
leakage, external dataset isolation, train-only class weights and RGB stats,
reproducible ID-only manifest export (no images), and Notebook 02 invariants.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ml.preprocessing.fundus import PreprocessingConfig
from ml.preprocessing.isolation import (
    assert_external_isolation,
    assert_no_split_leakage,
    compute_train_channel_stats,
    compute_train_class_weights,
    reconcile_dataset_accounting,
)
from ml.preprocessing.splits import (
    analyze_aptos_duplicates,
    assign_stratified_group_splits,
    create_leakage_resistant_splits,
    export_reproducible_id_manifests,
    load_split_config,
    save_split_manifests,
)


def _make_synthetic_fundus_png(
    seed: int,
    size: tuple[int, int] = (240, 180),
    brightness_delta: int = 0,
    jpeg_roundtrip: bool = False,
) -> bytes:
    """Render a deterministic synthetic fundus PNG with distinct retinal landmarks."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    radius = min(w, h) // 2 - 10

    base_r = int(np.clip(145 + rng.integers(-25, 25) + brightness_delta, 35, 235))
    base_g = int(np.clip(88 + rng.integers(-20, 20) + brightness_delta, 25, 220))
    base_b = int(np.clip(48 + rng.integers(-15, 15) + brightness_delta, 15, 200))
    cv2.circle(img, (cx, cy), radius, (base_r, base_g, base_b), thickness=-1)

    side = -1 if rng.random() < 0.5 else 1
    ox = cx + side * int(rng.integers(radius // 4, radius // 2))
    oy = cy + int(rng.integers(-radius // 4, radius // 4))
    cv2.circle(img, (ox, oy), max(6, radius // 5), (242, 224, 165), thickness=-1)

    for _ in range(9):
        ang = rng.uniform(0, 2 * np.pi)
        ln = rng.uniform(0.35, 0.85) * radius
        x2 = int(np.clip(ox + np.cos(ang) * ln, cx - radius + 5, cx + radius - 5))
        y2 = int(np.clip(oy + np.sin(ang) * ln, cy - radius + 5, cy + radius - 5))
        cv2.line(img, (ox, oy), (x2, y2), (38, 16, 12), int(rng.integers(1, 3)))

    for _ in range(6):
        lx = cx + int(rng.integers(-radius // 2, radius // 2))
        ly = cy + int(rng.integers(-radius // 2, radius // 2))
        col = (240, 220, 125) if rng.random() < 0.5 else (95, 18, 12)
        cv2.circle(img, (lx, ly), int(rng.integers(3, 7)), col, thickness=-1)

    pil = Image.fromarray(img, mode="RGB")
    if jpeg_roundtrip:
        jbuf = io.BytesIO()
        pil.save(jbuf, format="JPEG", quality=65)
        pil = Image.open(io.BytesIO(jbuf.getvalue())).convert("RGB")

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_aptos_zip(zip_path: Path) -> None:
    """Create a synthetic APTOS ZIP with 5 grades, exact/near duplicates, 1 missing, 1 corrupt."""
    rows = ["id_code,diagnosis"]
    counts_by_grade = {0: 20, 1: 10, 2: 15, 3: 8, 4: 10}
    seed_counter = 2000

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("aptos2019/test.csv", "id_code\ntest_a\ntest_b\n")

        for grade, n_items in counts_by_grade.items():
            for idx in range(n_items):
                img_id = f"g{grade}_{idx:02d}"
                seed_counter += 1
                raw = _make_synthetic_fundus_png(seed=seed_counter)
                rows.append(f"{img_id},{grade}")
                zf.writestr(f"aptos2019/train_images/{img_id}.png", raw)

                # Inject an exact byte duplicate and a JPEG near-duplicate for idx == 0.
                if idx == 0:
                    exact_id = f"g{grade}_exactdup"
                    rows.append(f"{exact_id},{grade}")
                    zf.writestr(f"aptos2019/train_images/{exact_id}.png", raw)

                    near_id = f"g{grade}_neardup"
                    near_raw = _make_synthetic_fundus_png(
                        seed=seed_counter, brightness_delta=8, jpeg_roundtrip=True
                    )
                    rows.append(f"{near_id},{grade}")
                    zf.writestr(f"aptos2019/train_images/{near_id}.png", near_raw)

        # Include 1 missing image row and 1 corrupted image row to verify reconciliation.
        rows.append("missing_img_row,1")
        rows.append("corrupt_img_row,2")
        zf.writestr("aptos2019/train_images/corrupt_img_row.png", b"corrupt-png-bytes")

        zf.writestr("aptos2019/train.csv", "\n".join(rows) + "\n")


def test_two_stage_analysis_splits_accounting_and_id_manifest_export(tmp_path: Path) -> None:
    zip_path = tmp_path / "aptos_synth.zip"
    _build_synthetic_aptos_zip(zip_path)

    split_cfg = load_split_config("configs/splits.yaml")
    prep_cfg = PreprocessingConfig(target_size=64)

    # Step 1: Validate duplicates before splitting (as Notebook 02 does).
    analysis = analyze_aptos_duplicates(source_path=zip_path, split_config=split_cfg)
    assert len(analysis.skipped_missing) == 1
    assert len(analysis.skipped_corrupted) == 1
    assert analysis.dedup_diagnostics["exact_duplicate_groups"] == 5
    assert analysis.dedup_diagnostics["multi_image_duplicate_groups"] == 5
    assert analysis.dedup_diagnostics["max_group_size"] == 3

    # Step 2: Generate splits reusing precomputed analysis + check reproducibility.
    records_run1, summary_run1 = create_leakage_resistant_splits(
        source_path=zip_path,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
        precomputed_analysis=analysis,
    )
    records_run2, _ = create_leakage_resistant_splits(
        source_path=zip_path,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
    )

    map1 = {r["id_code"]: (r["split"], r["dup_group_id"]) for r in records_run1}
    map2 = {r["id_code"]: (r["split"], r["dup_group_id"]) for r in records_run2}
    assert map1 == map2

    # Every exact + near duplicate trio must remain together in the same split.
    for grade in range(5):
        s_base, g_base = map1[f"g{grade}_00"]
        s_exact, g_exact = map1[f"g{grade}_exactdup"]
        s_near, g_near = map1[f"g{grade}_neardup"]
        assert g_base == g_exact == g_near
        assert s_base == s_exact == s_near

    # Accounting reconciles all 75 rows (63 base + 10 dups + 1 missing + 1 corrupt).
    acct = summary_run1["accounting"]
    assert acct["reconciled"] is True
    assert acct["csv_valid_labelled_rows"] == 75
    assert acct["skipped_missing_images"] == 1
    assert acct["skipped_corrupted_images"] == 1
    assert acct["assigned_total"] == 73
    assert sum(acct["assigned_by_split"].values()) == 73

    # Train-only class weights & channel stats.
    weights = {int(k): v for k, v in summary_run1["train_only_class_weights"].items()}
    assert len(weights) == 5 and weights[0] < weights[3]
    assert np.isclose(np.mean(list(weights.values())), 1.0, atol=1e-4)
    assert summary_run1["train_only_channel_stats"]["num_images"] == acct["assigned_by_split"]["train"]

    # Runtime manifests (artifacts) and version-controlled ID-only manifests.
    saved_runtime = save_split_manifests(records_run1, summary_run1, output_dir=tmp_path / "runtime")
    for key in ("all_splits_csv", "train_csv", "val_csv", "test_csv", "split_summary_json"):
        assert saved_runtime[key].exists()

    id_export_dir = tmp_path / "id_manifests"
    exported = export_reproducible_id_manifests(
        records=records_run1,
        summary=summary_run1,
        split_config=split_cfg,
        preprocessing_config=prep_cfg,
        export_dir=id_export_dir,
        real_dataset_validated=False,
    )
    for key in ("train_ids_csv", "val_ids_csv", "test_ids_csv", "split_config_snapshot_yaml", "dataset_metadata_json"):
        assert exported[key].exists()

    # Verify ID-only CSVs contain strictly 4 safe columns (no image paths/bytes).
    with exported["train_ids_csv"].open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["id_code", "diagnosis", "split", "dup_group_id"]

    # Export refuses directory containing forbidden image files.
    (id_export_dir / "accidental.png").write_bytes(b"png")
    with pytest.raises(ValueError, match="Forbidden image/archive file"):
        export_reproducible_id_manifests(
            records=records_run1,
            summary=summary_run1,
            split_config=split_cfg,
            export_dir=id_export_dir,
        )


def test_accounting_reconciliation_raises_on_mismatch() -> None:
    csv_val = {
        "total_rows": 10,
        "valid_labelled_rows": 10,
        "missing_id_rows": 0,
        "missing_label_rows": 0,
        "invalid_label_count": 0,
        "duplicate_id_count": 0,
    }
    assigned = [{"id_code": f"i{k}", "split": "train"} for k in range(8)]
    with pytest.raises(ValueError, match="Labelled row accounting mismatch"):
        reconcile_dataset_accounting(
            csv_validation=csv_val,
            assigned_records=assigned,
            skipped_missing_images=1,
            skipped_corrupted_images=0,  # 8 + 1 + 0 = 9 != 10
        )


def test_isolation_assertions_fail_loudly_on_leakage_and_external_overlap() -> None:
    base_records = [
        {"id_code": "t1", "diagnosis": 0, "sha256": "s1", "phash": "p1", "dhash": "h1", "dup_group_id": "g1", "split": "train"},
        {"id_code": "v1", "diagnosis": 1, "sha256": "s2", "phash": "p2", "dhash": "h2", "dup_group_id": "g2", "split": "val"},
        {"id_code": "e1", "diagnosis": 2, "sha256": "s3", "phash": "p3", "dhash": "h3", "dup_group_id": "g3", "split": "test"},
    ]
    assert_no_split_leakage(base_records)

    leaked_group = list(base_records) + [
        {"id_code": "e2", "diagnosis": 0, "sha256": "s4", "phash": "p4", "dhash": "h4", "dup_group_id": "g1", "split": "test"}
    ]
    with pytest.raises(ValueError, match="Duplicate-group leakage"):
        assert_no_split_leakage(leaked_group)

    leaked_sha = list(base_records) + [
        {"id_code": "e3", "diagnosis": 0, "sha256": "s1", "phash": "p5", "dhash": "h5", "dup_group_id": "g5", "split": "test"}
    ]
    with pytest.raises(ValueError, match="Exact SHA-256 image leakage"):
        assert_no_split_leakage(leaked_sha)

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
    tiny_records = [
        {"id_code": "a1", "diagnosis": 0, "sha256": "sa1", "dup_group_id": "grp_a"},
        {"id_code": "a2", "diagnosis": 0, "sha256": "sa2", "dup_group_id": "grp_a"},
        {"id_code": "b1", "diagnosis": 1, "sha256": "sb1", "dup_group_id": "grp_b"},
        {"id_code": "c1", "diagnosis": 2, "sha256": "sc1", "dup_group_id": "grp_c"},
        {"id_code": "d1", "diagnosis": 3, "sha256": "sd1", "dup_group_id": "grp_d"},
    ]
    assigned, meta = assign_stratified_group_splits(tiny_records, seed=42)
    by_id = {r["id_code"]: r["split"] for r in assigned}
    assert by_id["a1"] == by_id["a2"]
    assert len(meta["stratification_limitations"]) >= 2
    assert any("patient identifiers" in msg for msg in meta["stratification_limitations"])


def test_colab_splits_notebook_visual_inspection_accounting_and_syntax() -> None:
    nb_path = Path("notebooks/02_aptos_splits_and_preprocessing.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7

    combined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "MOUNT_GOOGLE_DRIVE = False" in combined
    assert "analyze_aptos_duplicates" in combined
    assert "Largest Verified Duplicate Groups" in combined
    assert "Label-Conflicting Duplicate Groups" in combined
    assert "DUPLICATE_GROUPING_VALIDATED" in combined
    assert "create_leakage_resistant_splits" in combined
    assert "export_reproducible_id_manifests" in combined
    assert "reconciled" in combined
    assert "preprocess_fundus_image" in combined
    assert "assess_image_quality" in combined

    for idx, cell in enumerate(code_cells):
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in notebook code cell {idx}: {exc}")
