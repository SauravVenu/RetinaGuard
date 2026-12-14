# RetinaGuard — Project Status

**Last Updated:** 2026-12-14  
**Active Branch:** `phase-1/verified-dedup-splits` (Phase 1 hardening — not yet merged to `main`)  
**Phase:** Phase 1 — Verified Deduplication & Leakage-Resistant Splitting Implemented (Real APTOS Colab Validation Pending)  
**Model Training Started:** No (Phase 2 blocked until Phase 1 is validated on real APTOS 2019)

---

## Completed Work

- **Workspace, Architecture & GitHub Setup (`main`):**
  - Repository layout, `.gitignore`, `README.md`, `docs/PROJECT_ARCHITECTURE.md`, `docs/AGENT_HANDOFF.md`.
  - Connected to `https://github.com/SauravVenu/RetinaGuard.git`.
  - Local toolchain verified: Python `3.14.11` (`pip 26.3`), Git `2.56.1.windows.2`, Node.js `v26.15.0` (`npm.cmd 11.21.3`).
- **APTOS 2019 Dataset Audit & Colab Recovery (`50b0105`, `299b4d4`):**
  - `ml/preprocessing/aptos_audit.py`, `ml/preprocessing/colab_data.py`, `notebooks/01_aptos_dataset_audit.ipynb` (existing audit code preserved intact).
- **Phase 1 Verified Two-Stage Deduplication & Leakage-Resistant Splits (`phase-1/verified-dedup-splits`):**
  - Created `ml/preprocessing/dedup.py` — preserves exact **SHA-256** duplicate detection, crops black circular borders via `crop_black_borders` before computing **64-bit 2D DCT pHash** + **64-bit dHash**, verifies Stage-1 candidates via **masked Pearson NCC** and **masked SSIM** on `64x64` CLAHE-normalized cropped interiors, and uses **bounded-diameter complete-linkage clustering** (`max_cluster_phash_diameter=14`, `max_cluster_dhash_diameter=14`, `min_cluster_ncc=0.85`, `min_cluster_ssim=0.75`, `max_cluster_size=20`) to prevent unbounded single-linkage transitive mega-clusters.
  - Evaluated and documented thresholds on a 425-pair synthetic fundus benchmark in `docs/DEDUP_THRESHOLD_CALIBRATION.md` (`max_phash=12`, `max_dhash=12`, `min_ncc=0.88`, `min_ssim=0.80` -> Precision `1.0000`, Recall `0.9520`, F1 `0.9754`, FPR `0.0000` on synthetic pairs).
  - Updated `configs/splits.yaml`, `ml/preprocessing/isolation.py`, and `ml/preprocessing/splits.py`:
    - Added `analyze_aptos_duplicates()` so Notebook 02 inspects cluster sizes, cluster diameters, blocked chaining edges, label-conflict groups, and threshold sensitivity **before** generating splits.
    - Added hard row-accounting reconciliation (`reconcile_dataset_accounting`) asserting `csv_total_rows` -> `valid_labelled_rows` -> `train + val + test + skipped_missing + skipped_corrupted`.
    - Added `export_reproducible_id_manifests()` targeting version-controlled `manifests/splits/` (`train_ids.csv`, `val_ids.csv`, `test_ids.csv` with strictly `id_code,diagnosis,split,dup_group_id` — zero image data — plus `split_config_snapshot.yaml` and `dataset_metadata.json`).
  - Updated `notebooks/02_aptos_splits_and_preprocessing.ipynb` with validation-first ordering, threshold sensitivity printout, side-by-side border-cropped **visual inspection** panels for the largest and label-conflicting groups, reconciled accounting assertions, and ID-only manifest export (Drive disabled by default; Kaggle Secret recovery preserved).
  - Added `manifests/splits/README.md` (real APTOS ID manifests intentionally not committed until real Colab execution & visual inspection complete).
  - Executed local test suite `.venv\Scripts\python.exe -m pytest tests/ -v` — **29 passed in 9.71s** across `test_aptos_audit.py`, `test_colab_data.py`, `test_dedup_calibration.py`, `test_preprocessing_and_quality.py`, and `test_splits_and_isolation.py`.

---

## Actual Dataset Execution Evidence & Unresolved Phase 1 Items

- **Real APTOS 2019 (3,662 images) has NOT been processed on this local machine** (the APTOS archive is only accessed inside Google Colab via `KAGGLE_API_TOKEN`, never downloaded locally).
- **Unresolved before closing Phase 1 / starting Phase 2:**
  1. Execute `notebooks/02_aptos_splits_and_preprocessing.ipynb` on branch `phase-1/verified-dedup-splits` in Google Colab against the real 3,662-image APTOS archive.
  2. Visually inspect Cell 4 (threshold sensitivity + `max_group_size` + `blocked_chaining_edge_count` + `label_conflict_group_count`) and Cell 5 (side-by-side cropped images of largest and label-conflicting groups) to verify zero false-positive mega-clusters on real APTOS images (adjusting `configs/splits.yaml` if real retinal smoothness warrants tightening `min_ncc`/`min_ssim`).
  3. Confirm Cell 6 accounting reconciles all 3,662 labelled rows and commit the exported ID-only manifests (`manifests/splits/train_ids.csv`, `val_ids.csv`, `test_ids.csv`, `split_config_snapshot.yaml`, `dataset_metadata.json` — zero images) to `phase-1/verified-dedup-splits` before merging to `main`.
  4. Do **not** begin Phase 2 (EfficientNet-B0 training) until steps 1–3 are verified.
