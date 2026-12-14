"""Local unit tests for the APTOS 2019 dataset audit module and Colab notebook.

All tests run on synthetic fundus PNGs packed into temporary ZIP archives or
directories via ``tmp_path`` — zero dependency on the real APTOS dataset.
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

from ml.preprocessing.aptos_audit import (
    AuditConfig,
    analyze_class_distribution,
    compute_dhash_int,
    find_near_duplicate_groups,
    run_aptos_audit,
    validate_train_csv,
)


def _make_fundus_bytes(
    size: tuple[int, int] = (160, 120),
    mode: str = "RGB",
    seed: int = 0,
    brightness_delta: int = 0,
) -> bytes:
    """Create a synthetic fundus-like image PNG in memory with distinct structure."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx, cy = w // 2, h // 2
    radius = min(w, h) // 2 - 6
    base_r = int(np.clip(145 + rng.integers(-25, 25) + brightness_delta, 20, 245))
    base_g = int(np.clip(85 + rng.integers(-20, 20) + brightness_delta, 10, 245))
    base_b = int(np.clip(45 + rng.integers(-15, 15) + brightness_delta, 5, 245))
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(base_r, base_g, base_b))

    # Add distinct geometric landmarks (optic disc + vessel chords) per seed.
    disc_x = cx + int(rng.integers(-radius // 3, radius // 3))
    disc_y = cy + int(rng.integers(-radius // 3, radius // 3))
    disc_r = max(6, radius // 5)
    draw.ellipse(
        (disc_x - disc_r, disc_y - disc_r, disc_x + disc_r, disc_y + disc_r),
        fill=(min(255, base_r + 70), min(255, base_g + 60), min(255, base_b + 30)),
    )
    for _ in range(5):
        x1 = cx + int(rng.integers(-radius // 2, radius // 2))
        y1 = cy + int(rng.integers(-radius // 2, radius // 2))
        x2 = cx + int(rng.integers(-radius // 2, radius // 2))
        y2 = cy + int(rng.integers(-radius // 2, radius // 2))
        draw.line((x1, y1, x2, y2), fill=(max(0, base_r - 60), 20, 15), width=2)

    if mode != "RGB":
        img = img.convert(mode)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_train_csv_catches_missing_invalid_and_duplicate_rows() -> None:
    csv_text = (
        "id_code,diagnosis\n"
        "img_0,0\n"
        "img_1,1\n"
        "img_1,2\n"       # duplicate id_code
        ",3\n"            # missing id_code
        "img_missing,\n"  # missing diagnosis
        "img_nan,NaN\n"   # NaN diagnosis
        "img_oob,5\n"     # out-of-range grade
        "img_bad,abc\n"   # non-numeric grade
        "img_4,4\n"
    ).encode("utf-8")

    valid_records, report = validate_train_csv(csv_text)
    assert [r["id_code"] for r in valid_records] == ["img_0", "img_1", "img_4"]
    assert [r["diagnosis"] for r in valid_records] == [0, 1, 4]
    assert report["has_patient_id_column"] is False
    assert report["total_rows"] == 9
    assert report["valid_labelled_rows"] == 3
    assert report["missing_id_rows"] == 1
    assert report["missing_label_rows"] == 2
    assert report["invalid_label_count"] == 2
    assert report["duplicate_id_count"] == 1


def test_analyze_class_distribution_reports_imbalance_ratio() -> None:
    records = (
        [{"id_code": f"a{i}", "diagnosis": 0} for i in range(10)]
        + [{"id_code": f"b{i}", "diagnosis": 1} for i in range(2)]
        + [{"id_code": f"c{i}", "diagnosis": 2} for i in range(5)]
        + [{"id_code": f"d{i}", "diagnosis": 3} for i in range(1)]
        + [{"id_code": f"e{i}", "diagnosis": 4} for i in range(2)]
    )
    dist = analyze_class_distribution(records)
    assert dist["total_labelled"] == 20
    assert dist["majority_to_minority_ratio"] == 10.0
    assert dist["missing_classes"] == []
    assert dist["per_class"][0]["percentage"] == 50.0


def test_dhash_and_near_duplicate_clustering() -> None:
    raw_a = _make_fundus_bytes(size=(200, 160), seed=101)
    raw_a_shifted = _make_fundus_bytes(size=(200, 160), seed=101, brightness_delta=12)
    raw_b = _make_fundus_bytes(size=(200, 160), seed=999)

    hashes = {
        "img_a": compute_dhash_int(Image.open(io.BytesIO(raw_a))),
        "img_a_near": compute_dhash_int(Image.open(io.BytesIO(raw_a_shifted))),
        "img_b": compute_dhash_int(Image.open(io.BytesIO(raw_b))),
    }
    groups = find_near_duplicate_groups(hashes, max_hamming_distance=4)
    assert groups == [["img_a", "img_a_near"]]


def test_run_aptos_audit_on_synthetic_zip_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "aptos2019-synthetic.zip"
    out_dir = tmp_path / "audit_out"

    # Build synthetic APTOS ZIP with nested folder, unlabelled test.csv,
    # all 5 grades, heterogeneous resolutions/modes, exact & near duplicates
    # (including a label conflict), 1 missing image, 1 orphan image, 1 corrupt image.
    img_g0_a = _make_fundus_bytes(size=(160, 120), mode="RGB", seed=10)
    img_g0_near = _make_fundus_bytes(size=(160, 120), mode="RGB", seed=10, brightness_delta=10)
    img_g1 = _make_fundus_bytes(size=(200, 200), mode="RGBA", seed=20)
    img_g2 = _make_fundus_bytes(size=(180, 140), mode="RGB", seed=30)
    img_g3 = _make_fundus_bytes(size=(180, 140), mode="L", seed=40)
    img_g4 = _make_fundus_bytes(size=(240, 180), mode="RGB", seed=50)
    orphan_img = _make_fundus_bytes(size=(160, 120), mode="RGB", seed=77)

    train_csv = (
        "id_code,diagnosis\n"
        "g0_orig,0\n"
        "g0_exact_dup_conflict,2\n"  # exact byte duplicate of g0_orig with conflicting grade!
        "g0_near_dup,0\n"            # near duplicate of g0_orig
        "g1_rgba,1\n"
        "g2_rgb,2\n"
        "g3_gray,3\n"
        "g4_rgb,4\n"
        "missing_row,1\n"            # image missing from train_images/
        "corrupt_row,3\n"            # corrupted bytes in train_images/
    )
    test_csv = "id_code\ntest_001\ntest_002\n"

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("aptos2019/train.csv", train_csv)
        zf.writestr("aptos2019/test.csv", test_csv)
        zf.writestr("aptos2019/train_images/g0_orig.png", img_g0_a)
        zf.writestr("aptos2019/train_images/g0_exact_dup_conflict.png", img_g0_a)
        zf.writestr("aptos2019/train_images/g0_near_dup.png", img_g0_near)
        zf.writestr("aptos2019/train_images/g1_rgba.png", img_g1)
        zf.writestr("aptos2019/train_images/g2_rgb.png", img_g2)
        zf.writestr("aptos2019/train_images/g3_gray.png", img_g3)
        zf.writestr("aptos2019/train_images/g4_rgb.png", img_g4)
        zf.writestr("aptos2019/train_images/corrupt_row.png", b"not-a-valid-png-payload")
        zf.writestr("aptos2019/train_images/orphan_extra.png", orphan_img)

    report = run_aptos_audit(
        source_path=zip_path,
        output_dir=out_dir,
        config=AuditConfig(near_dup_hamming_threshold=4, samples_per_class=2, seed=42),
    )

    assert report["archive"]["source_type"] == "zip"
    assert report["test_csv"]["found"] is True
    assert report["test_csv"]["has_diagnosis_labels"] is False
    assert report["csv_validation"]["has_patient_id_column"] is False
    assert report["csv_validation"]["valid_labelled_rows"] == 9

    integrity = report["image_integrity"]
    assert integrity["missing_image_count"] == 1
    assert integrity["missing_image_examples"] == ["missing_row"]
    assert integrity["orphan_image_count"] == 1
    assert integrity["orphan_image_examples"] == ["orphan_extra"]
    assert integrity["corrupted_image_count"] == 1
    assert integrity["corrupted_images"][0]["id_code"] == "corrupt_row"
    assert integrity["readable_images"] == 7

    props = report["image_properties"]
    assert props["modes"] == {"L": 1, "RGB": 5, "RGBA": 1}
    assert props["unique_resolutions_count"] == 4

    dups = report["duplicates"]
    assert dups["exact_duplicate_group_count"] == 1
    assert dups["exact_duplicate_label_conflict_groups"] == 1
    assert dups["near_duplicate_group_count"] == 1
    assert dups["near_duplicate_image_count"] == 3  # g0_orig + exact dup + near dup
    assert dups["near_duplicate_label_conflict_groups"] == 1

    # Verify all generated artifacts exist and are non-empty.
    for artifact_key in (
        "report_json",
        "class_distribution_chart",
        "dimension_distribution_chart",
        "sample_grid_chart",
    ):
        artifact_path = Path(report["artifacts"][artifact_key])
        assert artifact_path.exists()
        assert artifact_path.stat().st_size > 0


def test_run_aptos_audit_on_extracted_directory(tmp_path: Path) -> None:
    ds_dir = tmp_path / "aptos_extracted"
    img_dir = ds_dir / "train_images"
    img_dir.mkdir(parents=True)

    rows = ["id_code,diagnosis"]
    for grade in range(5):
        img_id = f"sample_g{grade}"
        rows.append(f"{img_id},{grade}")
        (img_dir / f"{img_id}.png").write_bytes(_make_fundus_bytes(seed=300 + grade))
    (ds_dir / "train.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    report = run_aptos_audit(
        source_path=ds_dir,
        output_dir=tmp_path / "dir_out",
        config=AuditConfig(samples_per_class=1, seed=7),
    )
    assert report["archive"]["source_type"] == "directory"
    assert report["image_integrity"]["readable_images"] == 5
    assert report["image_integrity"]["corrupted_image_count"] == 0
    assert report["duplicates"]["exact_duplicate_group_count"] == 0


def test_colab_audit_notebook_structure_and_python_syntax() -> None:
    nb_path = Path("notebooks/01_aptos_dataset_audit.ipynb")
    assert nb_path.exists(), "notebooks/01_aptos_dataset_audit.ipynb must exist"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5

    combined_source = "\n".join("".join(c["source"]) for c in code_cells)
    assert "drive.mount" in combined_source
    assert "APTOS_SOURCE_PATH" in combined_source
    assert "run_aptos_audit" in combined_source

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        try:
            ast.parse(src)
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in notebook code cell {idx}: {exc}")
