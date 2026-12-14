# Reproducible ID-Only Split Manifests (Phase 1)

This version-controlled directory stores **only lightweight ID-based split manifests, configuration snapshots, and dataset metadata** for APTOS 2019 — **never** retinal images, archives, model weights, or credentials.

## Methodology & Scientific Limitations

- **Duplicate-aware splitting (not patient-level):** `ml/preprocessing/dedup.py` and `ml/preprocessing/splits.py` group exact byte duplicates (SHA-256) and two-stage visually verified near-duplicates (border-cropped 64-bit pHash + dHash, masked Pearson NCC `>= 0.88`, masked SSIM `>= 0.80`, bounded-diameter complete-linkage clustering) so no duplicate group crosses train/val/test boundaries.
- **No patient IDs in APTOS 2019:** APTOS 2019 does **not** provide patient identifiers. These splits are **duplicate-group-aware**, not guaranteed patient-level independent splits (e.g., distinct left/right eyes or separate visits of the same patient cannot be guaranteed separated).
- **Manual visual-confirmation safeguard:** Cell 6 of `notebooks/02_aptos_splits_and_preprocessing.ipynb` enforces `DUPLICATE_GROUPING_VALIDATED = False` by default so duplicate-group visual inspection (Cell 5) must be explicitly confirmed before generating splits.
- **Synthetic vs. real-dataset separation:** Synthetic calibration benchmarks are recorded separately in `docs/DEDUP_THRESHOLD_CALIBRATION.md` (`425` synthetic pairs) and are **not** real APTOS validation results.

## Phase 1 Evidence & Artifact Verification Status

| Artifact Category | Expected Location | Current Status in Repository / Workspace |
| --- | --- | --- |
| **Notebook 01 (APTOS Audit)** | `notebooks/01_aptos_dataset_audit.ipynb` | Retained as completed (no rerun); notebook contains no saved cell outputs (`execution_count: null`) |
| **Audit Report & Charts** | `artifacts/audit/audit_report.json` + chart PNGs (gitignored under `artifacts/`) | **Unavailable / Missing** (`artifacts/` contains only `.gitkeep`) |
| **Split Manifests (ID-only)** | `manifests/splits/train_ids.csv`, `val_ids.csv`, `test_ids.csv` | **Unavailable / Missing** (actual APTOS split counts not yet verified in repo) |
| **Split Config & Metadata** | `manifests/splits/split_config_snapshot.yaml`, `manifests/splits/dataset_metadata.json` | **Unavailable / Missing** |
| **Visual Inspection Evidence** | `notebooks/02_aptos_splits_and_preprocessing.ipynb` Cells 5 & 8 outputs or saved screenshots | **Unavailable / Missing** (Cells 5 & 8 have `execution_count: null` and no saved outputs; no screenshots found in repo/artifacts) |
| **Synthetic Calibration Doc** | `docs/DEDUP_THRESHOLD_CALIBRATION.md` | Present (synthetic benchmark only; not real APTOS data) |

## Expected Files Once Real Colab Validation Outputs Are Added

Once `notebooks/02_aptos_splits_and_preprocessing.ipynb` is validated on the real APTOS 2019 archive (3,662 labelled rows in `train.csv`), `export_reproducible_id_manifests()` writes:

- `train_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `val_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `test_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `split_config_snapshot.yaml` — exact split, deduplication, and preprocessing parameters used
- `dataset_metadata.json` — reconciled row accounting, actual split counts & distributions, duplicate-cluster diagnostics, train-only class weights, and train-only RGB channel statistics

## Current Closure Decision

- **Phase 1: NOT COMPLETE** — Code, synthetic tests, and the Cell 6 manual-confirmation safeguard (`DUPLICATE_GROUPING_VALIDATED = False`) are verified, but real APTOS audit outputs, visual-inspection evidence, and the five ID-only split manifests are missing from the repository/workspace. No synthetic or fabricated APTOS manifests are committed here.
