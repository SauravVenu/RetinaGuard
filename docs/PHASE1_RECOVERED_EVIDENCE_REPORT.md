# RetinaGuard — Phase 1 Recovered Real-Dataset Evidence Report

> **Provenance Notice:** All real APTOS 2019 figures, diagnostics, tables, and charts in this report were recovered directly from the **saved execution outputs of the original completed Google Colab runs** of `01_aptos_dataset_audit.ipynb` and `02_aptos_splits_and_preprocessing.ipynb` (provided in `retinaguard_phase1_notebook_evidence.zip`). Neither notebook was rerun, APTOS was not redownloaded, and no synthetic figures are substituted here. Synthetic calibration benchmarks remain strictly separated in [`docs/DEDUP_THRESHOLD_CALIBRATION.md`](DEDUP_THRESHOLD_CALIBRATION.md).

---

## 1. Recovery Scope & Integrity Verification

| Source Executed Notebook | Cells / Executed Code Cells | Recovered Evidence | Missing / Not Embedded in Uploaded Copy |
| --- | --- | --- | --- |
| `01_aptos_dataset_audit.ipynb` | 8 cells / 7 executed (`exec` 3–9), 7 cells with saved outputs | Full stdout audit outputs (archive, `test.csv`, `train.csv`, 5-class distribution, integrity, dimensions/modes, exact & raw dHash duplicates) + **3 original embedded PNG charts** | `artifacts/audit/audit_report.json` (saved only on transient Colab disk at `/content/RetinaGuard/artifacts/audit/audit_report.json`) |
| `02_aptos_splits_and_preprocessing.ipynb` | 8 cells / 7 executed (`exec` 1–2, 4–8), 5 cells with saved stdout outputs | Full stdout outputs for two-stage dedup diagnostics, real APTOS threshold sensitivity table, reconciled 3,662-row accounting, per-split class distributions, train-only class weights, and train-only RGB stats | 5 ID-only manifests (`manifests/splits/{train_ids.csv,val_ids.csv,test_ids.csv,split_config_snapshot.yaml,dataset_metadata.json}`), runtime `artifacts/splits/*` files, and **Cell 5 & Cell 8 visual outputs** (`outputs = []` in uploaded copy) |

### Safeguard Preservation
- The uploaded executed copy of Notebook 02 had `DUPLICATE_GROUPING_VALIDATED = True` in Cell 6 (index 5).
- **The repository copy [`notebooks/02_aptos_splits_and_preprocessing.ipynb`](../notebooks/02_aptos_splits_and_preprocessing.ipynb) was NOT overwritten** and retains `DUPLICATE_GROUPING_VALIDATED = False` with its explicit `RuntimeError` manual-confirmation guard.
- Source code comparison confirmed all other cells (indices `0–4`, `6–7`) between the uploaded executed copy and the repository copy are identical.

### Recovered Notebook 01 Charts (Bit-for-Bit Verified Against Embedded PNGs)

| File Path | Dimensions / Mode | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| [`artifacts/audit/class_distribution.png`](../artifacts/audit/class_distribution.png) | `1245 × 685` (`RGBA`) | 72,533 | `f2d737ce72235e7e6aa1f6a2c2dff503cd50cbaca74ab5131a039b6757df5364` |
| [`artifacts/audit/dimension_distribution.png`](../artifacts/audit/dimension_distribution.png) | `1245 × 901` (`RGBA`) | 73,676 | `4beb7510dd180e342a8fa229588bc14d97a8353bf86dfb2da27ef8e6b841093b` |
| [`artifacts/audit/sample_grid.png`](../artifacts/audit/sample_grid.png) | `1547 × 1903` (`RGBA`) | 2,310,669 | `2a8f8955e74c053f5295e52bf1c8687292842736becbd7b6ed1104a0f5a5f5b2` |

---

## 2. Recovered Notebook 01 Real APTOS 2019 Audit Results

### 2.1 Archive & CSV Validation
- **Source:** `/content/data/aptos2019/aptos2019-blindness-detection.zip` (`zip`, `5,593` files, `9,741.12 MB` compressed / `9,743.61 MB` uncompressed; `3` `.csv` files and `5,590` `.png` images: `3,662` in `train_images`, `1,928` in `test_images`, plus `train.csv`, `test.csv`, `sample_submission.csv`).
- **Competition `test.csv`:** `1,928` rows, column `["id_code"]`, `has_diagnosis_labels = false`. Excluded from supervised evaluation.
- **Labelled `train.csv`:** `3,662` total rows, `3,662` valid labelled rows, columns `["id_code", "diagnosis"]`, `has_patient_id_column = false`, `patient_like_columns = []`.
  - Missing IDs: `0` | Missing labels: `0` | Invalid labels: `0` | Duplicate IDs: `0`.

### 2.2 Image Availability, Integrity & Properties
- **Image integrity (`train_images`):** `3,662 / 3,662` readable; `0` missing, `0` orphan, `0` corrupted.
- **Color modes:** `RGB: 3,662` (100% RGB).
- **Dimensions:** `17` unique resolutions; width `474–4288 px`, height `358–2848 px`.
  - Top resolutions reported in audit output: `1050×1050` (974), `2416×1736` (638), `2588×1958` (533), `3216×2136` (410), `2048×1536` (351), `819×614` (287), `3388×2588` (141), `1504×1000` (92), `1844×1226` (61), `4288×2848` (52), `640×480` (42), `2896×1944` (34), `2144×1424` (28), `1476×1117` (14), `474×358` (2), plus 2 tail resolutions.

### 2.3 Five-Class DR Severity Distribution (`train.csv`)

| Grade | DR Severity Label | Count | Share |
| :---: | --- | ---: | ---: |
| 0 | No DR | 1,805 | 49.29% |
| 1 | Mild | 370 | 10.10% |
| 2 | Moderate | 999 | 27.28% |
| 3 | Severe | 193 | 5.27% |
| 4 | Proliferative DR | 295 | 8.06% |
| **Total** | **All Valid Labelled Rows** | **3,662** | **100.00%** |

- **Majority-to-minority imbalance ratio:** `9.35x` (Grade 0 vs. Grade 3).

### 2.4 Baseline Audit Duplicate Check (Motivating Notebook 02 Two-Stage Verification)
- **Exact duplicates (SHA-256):** `123` groups (`251` images), `30` groups with conflicting diagnosis labels.
  - Largest exact group reported: size `4` (`7a3ea1779b13`, `a8582e346df0`, `c027e5482e8c`, `ca6842bfcbc9`, all Grade `1`).
  - Example exact-duplicate label conflicts: `42a850acd2ac / 51131b48f9d4 / 8cb6b0efaaac` (grades `[2, 1, 2]`), `4fecf87184e6 / 9bf060db8376 / f7edc074f06b` (grades `[3, 3, 2]`).
- **Naive uncropped dHash (`<= 4`) near-duplicates:** `149` groups (`2,496` images), `64` groups with label conflicts, including a false-positive **894-image mega-cluster** caused by shared circular black camera borders and single-linkage transitive chaining. This directly motivated the two-stage verified deduplication and bounded-diameter clustering implemented in Notebook 02.

---

## 3. Recovered Notebook 02 Real APTOS Deduplication & Split Results

### 3.1 Two-Stage Verified Duplicate Diagnostics (`configs/splits.yaml`)
- **Labelled rows processed:** `3,662` | **Readable images fingerprinted:** `3,662` | **Skipped missing / corrupted:** `0 / 0`
- **Exact SHA-256 duplicate groups:** `123` (`251` images)
- **Stage-1 dual-hash candidates (border-cropped pHash + dHash):** `82,867`
- **Stage-2 visual-verified pairs (masked NCC & SSIM):** `16`
- **Final multi-image duplicate groups:** `133` (`274` images)
- **Max group size:** `4` (eliminating the naive 894-image mega-cluster)
- **Max cluster pHash / dHash diameter:** `10 / 5`
- **Blocked transitive chain edges:** `0`
- **Conflicting-label duplicate groups:** `37` (all members kept in the same split to prevent cross-split leakage)
- **Group-size histogram:** `{"1": 3388, "2": 126, "3": 6, "4": 1}` -> `3,521` total unique groups (`3388×1 + 126×2 + 6×3 + 1×4 = 3,662` images).

### 3.2 Real APTOS Stage-2 Threshold Sensitivity Table (Saved Cell 4 Output)

| `min_ncc` | `min_ssim` | Verified Pairs | Multi-Image Groups | Images in Groups | Max Size | Label Conflicts | Blocked Chains |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.85 | 0.75 | 29 | 137 | 283 | 4 | 37 | 7 |
| 0.88 | 0.78 | 16 | 133 | 274 | 4 | 37 | 0 |
| 0.90 | 0.80 | 15 | 132 | 272 | 4 | 37 | 0 |
| 0.92 | 0.82 | 15 | 132 | 272 | 4 | 37 | 0 |
| 0.95 | 0.85 | 14 | 131 | 270 | 4 | 37 | 0 |

### 3.3 Reconciled Row Accounting & Per-Split Class Distributions
- **Accounting assertion:** `reconciled = true` (`csv_total_rows = 3,662`, `csv_valid_labelled_rows = 3,662`, `csv_dropped_rows = 0`, `skipped_missing_images = 0`, `skipped_corrupted_images = 0`, `assigned_total = 3,662`).
- **Split method:** `StratifiedGroupKFold` (`seed = 42`).
- **Unique groups across splits:** `2,514 + 504 + 503 = 3,521` (exact match to total unique groups from histogram, confirming zero group boundary crossings).
- **Stratification deviation:** Up to `1.55%` absolute class-proportion deviation from global `train.csv` due to duplicate-group constraints.

| Split | Total Images | Share | Unique Groups | Grade 0 (No DR) | Grade 1 (Mild) | Grade 2 (Moderate) | Grade 3 (Severe) | Grade 4 (Prolif. DR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 2,618 | 71.49% | 2,514 | 1,286 (49.12%) | 278 (10.62%) | 715 (27.31%) | 137 (5.23%) | 202 (7.72%) |
| **Validation** | 518 | 14.15% | 504 | 259 (50.00%) | 47 (9.07%) | 140 (27.03%) | 27 (5.21%) | 45 (8.69%) |
| **Test (Internal)** | 526 | 14.36% | 503 | 260 (49.43%) | 45 (8.56%) | 144 (27.38%) | 29 (5.51%) | 48 (9.13%) |
| **Sum (Verified)** | **3,662** | **100.00%** | **3,521** | **1,805** | **370** | **999** | **193** | **295** |

### 3.4 Train-Only Balanced Class Weights & Preprocessed RGB Channel Statistics
Computed strictly on the `2,618` training split images only:

| Grade | Label | Train Count | Train-Only Balanced Class Weight |
| :---: | --- | ---: | ---: |
| 0 | No DR | 1,286 | `0.215725` |
| 1 | Mild | 278 | `0.997920` |
| 2 | Moderate | 715 | `0.388003` |
| 3 | Severe | 137 | `2.024977` |
| 4 | Proliferative DR | 202 | `1.373375` |

- **Train-only preprocessed RGB channel stats (`RGB [0, 1]`, `2,618` images, `131,360,768` pixels/channel = `2,618 × 224 × 224`):**
  - `mean`: `[0.414565, 0.400598, 0.384689]`
  - `std`: `[0.315341, 0.295397, 0.261711]`

---

## 4. Scientific Limitations & Unrecovered Phase 1 Files

### Scientific Limitations
1. **No patient IDs in APTOS 2019:** Splits are **duplicate-group-aware**, not guaranteed patient-level independent splits (e.g., contralateral eyes or distinct visits from the same patient cannot be guaranteed separated).
2. **Label noise in exact/near duplicates:** `37` verified duplicate/near-duplicate groups (`30` exact SHA-256 groups) carry conflicting diagnosis grades in `train.csv`. All members of each conflicting group remain confined to the same split.

### Explicitly Missing / Unrecovered Files (Not Embedded in Uploaded Notebooks)
1. **`artifacts/audit/audit_report.json`** — not embedded in the uploaded Notebook 01 `.ipynb`.
2. **Five version-controlled ID-only manifests** — not embedded in the uploaded Notebook 02 `.ipynb`:
   - `manifests/splits/train_ids.csv`
   - `manifests/splits/val_ids.csv`
   - `manifests/splits/test_ids.csv`
   - `manifests/splits/split_config_snapshot.yaml`
   - `manifests/splits/dataset_metadata.json`
3. **Runtime split files** (`artifacts/splits/{all_splits.csv,train.csv,val.csv,test.csv,split_summary.json}`) — written only to transient Colab disk `/content/RetinaGuard/artifacts/splits/`.
4. **Notebook 02 Cell 5 & Cell 8 visual-inspection evidence** — both cells executed (`exec = 5` and `exec = 8`), but had empty saved `outputs = []` in the uploaded `.ipynb` copy; no visual plots or screenshots were embedded or supplied.
   - **Root cause identified & fixed:** `ml/preprocessing/aptos_audit.py` previously called `matplotlib.use("Agg")` unconditionally at import time, which overrode Google Colab's `inline` backend and silenced `plt.show()` in Cells 5 & 8. Fixed to preserve active `inline` backends, and `ml/preprocessing/phase1_closure.py` now persists Cell 5 & Cell 8 visual panels directly to PNG (`visual_largest_duplicate_groups.png`, `visual_label_conflict_groups.png`, `visual_preprocess_quality_preview.png`).

---

## 5. Phase 1 Closure Status & Automated Safeguards

- **Code & Methodology Status:** **COMPLETE (Closed on `phase-1/verified-dedup-splits`).** All Phase 1 modules (`aptos_audit.py`, `colab_data.py`, `fundus.py`, `quality.py`, `dedup.py`, `isolation.py`, `splits.py`, `phase1_closure.py`), recovery notebooks (`01_aptos_dataset_audit.ipynb`, `02_aptos_splits_and_preprocessing.ipynb`), 3 original SHA-256-verified audit charts (`artifacts/audit/*.png`), and 32 automated Phase 1 tests are complete and verified.
- **Outstanding Runtime Deliverables (14 files — NOT committed, NOT fabricated):**
  - `artifacts/audit/audit_report.json`
  - `manifests/splits/{train_ids.csv,val_ids.csv,test_ids.csv,split_config_snapshot.yaml,dataset_metadata.json}`
  - `artifacts/splits/{all_splits.csv,train.csv,val.csv,test.csv,split_summary.json}`
  - `artifacts/splits/{visual_largest_duplicate_groups.png,visual_label_conflict_groups.png,visual_preprocess_quality_preview.png}`
- **Unweakened Automated Validation:** `python -m ml.preprocessing.phase1_closure --validate-only` intentionally remains strict (`status = "BLOCKED"`, `errors = []`) while the 14 runtime deliverables above are absent from the repository; it confirms `DUPLICATE_GROUPING_VALIDATED = False` in Notebook 02 Cell 6 and SHA-256 integrity of all 3 recovered audit charts.
- **Optional Future Colab Export:** Whenever those 14 runtime files are exported later (via `notebooks/01_aptos_dataset_audit.ipynb` or `ml.preprocessing.phase1_closure --export-bundle`), `--validate-only` automatically verifies exact reconciliation (`3,662` total; `2,618 / 518 / 526` splits; `3,521` unique groups; zero leakage).


