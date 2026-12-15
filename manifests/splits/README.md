# Reproducible ID-Only Split Manifests (Phase 1)

This version-controlled directory stores **only lightweight ID-based split manifests, configuration snapshots, and dataset metadata** for APTOS 2019 — **never** retinal images, archives, model weights, or credentials.

## Methodology & Scientific Limitations

- **Duplicate-aware splitting (not patient-level):** `ml/preprocessing/dedup.py` and `ml/preprocessing/splits.py` group exact byte duplicates (SHA-256) and two-stage visually verified near-duplicates (border-cropped 64-bit pHash + dHash, masked Pearson NCC `>= 0.88`, masked SSIM `>= 0.80`, bounded-diameter complete-linkage clustering) so no duplicate group crosses train/val/test boundaries.
- **No patient IDs in APTOS 2019:** APTOS 2019 does **not** provide patient identifiers. These splits are **duplicate-group-aware**, not guaranteed patient-level independent splits (e.g., distinct left/right eyes or separate visits of the same patient cannot be guaranteed separated).
- **Manual visual-confirmation safeguard:** Cell 6 of `notebooks/02_aptos_splits_and_preprocessing.ipynb` enforces `DUPLICATE_GROUPING_VALIDATED = False` by default so duplicate-group visual inspection (Cell 5) must be explicitly confirmed before generating splits.
- **Synthetic vs. real-dataset separation:** Synthetic calibration benchmarks are recorded separately in `docs/DEDUP_THRESHOLD_CALIBRATION.md` (`425` synthetic pairs) and are **not** real APTOS validation results.

## Phase 1 Evidence & Artifact Verification Status

Real APTOS 2019 execution results recovered from the original saved Colab notebook outputs are documented in [`docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md`](../../docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md):

- **Real APTOS split counts (recovered from saved Notebook 02 stdout, `StratifiedGroupKFold`, `seed = 42`):** `3,662` labelled rows reconciled (`0` missing/corrupted/dropped) -> **Train `2,618` (71.49%, `2,514` groups)**, **Validation `518` (14.15%, `504` groups)**, **Test `526` (14.36%, `503` groups)** (`3,521` total unique groups across splits; zero group crossings).
- **Real APTOS duplicate diagnostics:** Exact SHA-256 `123` groups (`251` images); Stage-1 candidates `82,867`; Stage-2 verified pairs `16`; `133` multi-image duplicate groups (`274` images); max group size `4`; max cluster pHash/dHash diameter `10 / 5`; `0` blocked transitive chain edges; `37` label-conflict groups.
- **Train-only balanced class weights:** `{0: 0.215725, 1: 0.997920, 2: 0.388003, 3: 2.024977, 4: 1.373375}`.
- **Train-only preprocessed RGB channel stats (`RGB [0, 1]`, `2,618` images):** `mean = [0.414565, 0.400598, 0.384689]`, `std = [0.315341, 0.295397, 0.261711]`.

| Artifact Category | Expected Location | Current Status in Repository / Workspace |
| --- | --- | --- |
| **Recovered Evidence Report** | `docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md` | **Recovered & Verified** (from saved Notebook 01 & 02 Colab outputs; no rerun) |
| **Notebook 01 Audit Charts (3 PNGs)** | `artifacts/audit/class_distribution.png`, `dimension_distribution.png`, `sample_grid.png` | **Recovered & Verified** (SHA-256 bit-for-bit match to embedded Notebook 01 outputs) |
| **Notebook 01 Audit JSON** | `artifacts/audit/audit_report.json` | **Missing / Not Embedded** in uploaded Notebook 01 copy |
| **Split Manifests (ID-only)** | `manifests/splits/train_ids.csv`, `val_ids.csv`, `test_ids.csv` | **Missing / Not Embedded** in uploaded Notebook 02 copy |
| **Split Config & Metadata** | `manifests/splits/split_config_snapshot.yaml`, `manifests/splits/dataset_metadata.json` | **Missing / Not Embedded** in uploaded Notebook 02 copy |
| **Visual Inspection Evidence** | Notebook 02 Cells 5 & 8 outputs or saved screenshots | **Missing / Not Saved** (`outputs = []` in uploaded executed Notebook 02; repository copy preserves `DUPLICATE_GROUPING_VALIDATED = False`) |
| **Synthetic Calibration Doc** | `docs/DEDUP_THRESHOLD_CALIBRATION.md` | Present (synthetic 425-pair benchmark only; separated from real APTOS results) |

## Expected Files Once Real Colab Validation Outputs Are Added

Once the actual files exported by `export_reproducible_id_manifests()` are retrieved from Colab, this directory will hold:

- `train_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `val_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `test_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `split_config_snapshot.yaml` — exact split, deduplication, and preprocessing parameters used
- `dataset_metadata.json` — reconciled row accounting, actual split counts & distributions, duplicate-cluster diagnostics, train-only class weights, and train-only RGB channel statistics

## Current Closure Decision

- **Phase 1 Code & Methodology: COMPLETE (Closed); 14 Runtime Deliverables Outstanding.** All Phase 1 deduplication, split-isolation, preprocessing, quality-warning, Colab recovery, and strict validation code (`32 passed` tests) plus the recovered real APTOS 2019 audit results, 3 original SHA-256-verified audit charts (`artifacts/audit/*.png`), reconciled split counts (`2,618 / 518 / 526`), duplicate diagnostics (`133` multi-image groups / `274` images, max size `4`, `37` conflicts), train-only class weights, and train-only RGB statistics are documented in `docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md`.
- **Outstanding runtime-generated files (not committed, not fabricated):** `artifacts/audit/audit_report.json`, the 5 ID-only manifests (`manifests/splits/{train_ids.csv,val_ids.csv,test_ids.csv,split_config_snapshot.yaml,dataset_metadata.json}`), 5 runtime split artifacts (`artifacts/splits/{all_splits.csv,train.csv,val.csv,test.csv,split_summary.json}`), and 3 visual-inspection PNG panels (`artifacts/splits/{visual_largest_duplicate_groups.png,visual_label_conflict_groups.png,visual_preprocess_quality_preview.png}`). All safeguards (`DUPLICATE_GROUPING_VALIDATED = False`, `strict_validation=True`, and `--validate-only`) remain strictly enforced without weakening.
