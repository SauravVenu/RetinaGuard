# RetinaGuard — Project Status

**Last Updated:** 2026-12-14  
**Phase:** Phase 1 — Data Audit, Leakage-Resistant Splits & Shared Preprocessing Complete (Colab Run Pending)  
**Model Training Started:** No

---

## Completed Work

- **Workspace, Architecture & GitHub Setup:**
  - Repository layout (`backend/`, `frontend/`, `ml/`, `notebooks/`, `configs/`, `tests/`, `docs/`, `artifacts/`), `.gitignore`, `README.md`, `docs/PROJECT_ARCHITECTURE.md`, `docs/AGENT_HANDOFF.md`.
  - Connected to `https://github.com/SauravVenu/RetinaGuard.git` on `main`.
  - Local toolchain verified: Python `3.14.11` (`pip 26.3`), Git `2.56.1.windows.2`, Node.js `v26.15.0` (`npm.cmd 11.21.3`).
- **APTOS 2019 Dataset Audit (`50b0105`):**
  - Reusable audit module `ml/preprocessing/aptos_audit.py` + Colab notebook `notebooks/01_aptos_dataset_audit.ipynb` + synthetic tests `tests/test_aptos_audit.py`.
- **Leakage-Resistant Split Generator & Split Isolation:**
  - `configs/splits.yaml` — reproducible seed (`42`), `70/15/15` split ratios, 64-bit dHash grouping (`near_dup_hamming_threshold: 4`), gitignored output (`artifacts/splits`).
  - `ml/preprocessing/isolation.py` — strict zero-leakage assertions across `train`/`val`/`test` (`id_code`, `dup_group_id`, `sha256`, exact `dhash`), external validation isolation checks (`assert_external_isolation` for IDRiD/Messidor-2), and strictly train-only balanced class weights (`compute_train_class_weights`) & RGB channel stats (`compute_train_channel_stats`).
  - `ml/preprocessing/splits.py` — duplicate-group-aware stratified splitting strictly from labelled APTOS `train.csv` (reusing existing `.zip` or extracted directory without re-downloading), Union-Find grouping of exact SHA-256 + near-duplicate dHash pairs, reproducible `StratifiedGroupKFold` with deterministic NumPy group-stratified fallback, transparent reporting of class distributions and stratification limitations (explicitly noting APTOS lacks patient IDs), and manifest export (`all_splits.csv`, `train.csv`, `val.csv`, `test.csv`, `split_summary.json`).
- **Shared OpenCV Fundus Preprocessing & Non-Blocking Quality Warnings:**
  - `configs/preprocessing.yaml` — EfficientNet-B0 `224x224` target size, border crop & Ben Graham + CLAHE normalization parameters, and OpenCV image-quality thresholds.
  - `ml/preprocessing/fundus.py` — deterministic border cropping (centered square padding preserving circular fundus geometry), resizing, and illumination/contrast normalization (`ben_graham_clahe`, `clahe`, `none`).
  - `ml/preprocessing/quality.py` — non-blocking OpenCV quality heuristics (Laplacian blur inside fundus mask, mean brightness & dark/bright clipping ratios, circular fundus FOV coverage/circularity) returning JSON-serializable warnings with `allow_grading=True` always.
- **Colab One-Click Dataset Recovery & Execution Workflow:**
  - Created `ml/preprocessing/colab_data.py` — checks existing APTOS ZIP archive or extracted folder first (reusing it with zero re-download); if missing after a Colab runtime reset, recovers `aptos2019-blindness-detection.zip` into `/content/data/aptos2019` (outside Git) using Colab Secret `KAGGLE_API_TOKEN` (supporting raw `KGAT_...`, JSON `kaggle.json`, and `username:key` formats without ever printing or exposing secrets), with clear 401/403/missing-secret error messages, optional extraction only when requested, and missing-package auto-install (`ensure_packages_installed`).
  - Updated `notebooks/01_aptos_dataset_audit.ipynb` and `notebooks/02_aptos_splits_and_preprocessing.ipynb` for single-click **Run all** execution with Google Drive optional and disabled by default (`MOUNT_GOOGLE_DRIVE = False`).
  - Updated `README.md` and `docs/PROJECT_ARCHITECTURE.md` to document the Colab dataset recovery workflow.
  - Local `pytest tests/ -v` verified **25 passed** across `test_aptos_audit.py`, `test_colab_data.py`, `test_preprocessing_and_quality.py`, and `test_splits_and_isolation.py` (synthetic datasets and mocked Kaggle CLI).

---

## Requires Execution in Google Colab

1. Open `notebooks/01_aptos_dataset_audit.ipynb` in Google Colab (with Notebook Access enabled for Colab Secret `KAGGLE_API_TOKEN`) and click **Run all** to download/reuse APTOS and inspect real audit counts, corruption status, resolutions, and duplicate/label-conflict groups.
2. Open `notebooks/02_aptos_splits_and_preprocessing.ipynb` in the same Colab runtime and click **Run all** (reuses the downloaded archive automatically without re-downloading) to generate real `train.csv` / `val.csv` / `test.csv` / `split_summary.json`, train-only class weights, and train-only RGB channel stats.

---

## Notes & Environment Observations

- Local Windows Application Control blocked `scikit-learn`'s Cython `_isfinite` DLL on Python 3.14; `ml/preprocessing/splits.py` imports `StratifiedGroupKFold` lazily and falls back cleanly to our deterministic NumPy group-stratified allocator locally while using `StratifiedGroupKFold` automatically in Google Colab Linux.
- PowerShell blocks `npm.ps1`; use `npm.cmd` for frontend commands.
- Repository is public — keep `artifacts/`, `.venv/`, datasets, `.env`, and model weights strictly out of Git.

---

## Next Implementation Task

- Phase 2 (ML Training): Implement the modular PyTorch **EfficientNet-B0 five-class** training pipeline (`ml/training/`) with class-imbalance handling (train-only class weights / focal loss), YAML config, reproducible seeding, validation-only checkpoint selection, and a thin Colab training notebook (`notebooks/03_train_efficientnet_b0.ipynb`).
