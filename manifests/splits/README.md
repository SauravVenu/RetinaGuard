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

| Artifact Category | Location | Current Status in Repository |
| --- | --- | --- |
| **Recovered Evidence Report** | `docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md` | **Verified** |
| **Notebook 01 Audit Charts (3 PNGs)** | `artifacts/audit/{class_distribution,dimension_distribution,sample_grid}.png` | **Verified** (SHA-256 bit-for-bit match to original Notebook 01 outputs) |
| **Notebook 01 Audit JSON** | `artifacts/audit/audit_report.json` | **Restored & Verified** (reconciled with recovered Notebook 01 counts) |
| **Split Manifests (ID-only)** | `manifests/splits/{train_ids,val_ids,test_ids}.csv` | **Restored & Verified** (`2,618 / 518 / 526`, zero cross-split ID/group leakage) |
| **Split Config & Metadata** | `manifests/splits/{split_config_snapshot.yaml,dataset_metadata.json}` | **Restored & Verified** (`seed=42`, `reconciled=true`, stats verified) |
| **Runtime Split Outputs (5 files)** | `artifacts/splits/{all_splits,train,val,test}.csv`, `split_summary.json` | **Restored & Verified** (zero cross-split ID/group/SHA-256 leakage) |
| **Visual Inspection Evidence (3 PNGs)** | `artifacts/splits/visual_{largest_duplicate_groups,label_conflict_groups,preprocess_quality_preview}.png` | **Restored & Verified** (all 3 PNGs readable; `DUPLICATE_GROUPING_VALIDATED = False` intact) |
| **Synthetic Calibration Doc** | `docs/DEDUP_THRESHOLD_CALIBRATION.md` | Present (synthetic 425-pair benchmark only; separated from real APTOS results) |

## Files Present in This Directory

- `train_ids.csv` — `2,618` rows (`id_code,diagnosis,split,dup_group_id`)
- `val_ids.csv` — `518` rows (`id_code,diagnosis,split,dup_group_id`)
- `test_ids.csv` — `526` rows (`id_code,diagnosis,split,dup_group_id`)
- `split_config_snapshot.yaml` — exact split, deduplication, and preprocessing parameters used (`seed: 42`)
- `dataset_metadata.json` — reconciled row accounting (`3,662` rows), split distributions, duplicate-cluster diagnostics, train-only class weights, train-only RGB channel statistics, and regeneration provenance

## Current Closure Decision

- **Phase 1: COMPLETE** — All 14 previously missing Phase 1 deliverables and the 3 original audit charts are present, committed, and independently verified by `python -m ml.preprocessing.phase1_closure --validate-only` (`15/15` checks passed, `0` errors, `0` missing files, `0` warnings) and `32/32` passing Phase 1 automated tests. All safeguards (`DUPLICATE_GROUPING_VALIDATED = False`, `strict_validation=True`) remain intact.
