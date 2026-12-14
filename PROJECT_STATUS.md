# RetinaGuard — Project Status

**Last Updated:** 2026-12-14  
**Phase:** Phase 1 — APTOS 2019 Dataset Audit Implemented (Colab Execution Pending)  
**Model Training Started:** No

---

## Completed Work

- **Workspace, Architecture & GitHub Setup:**
  - Repository layout (`backend/`, `frontend/`, `ml/`, `notebooks/`, `configs/`, `tests/`, `docs/`, `artifacts/`), `.gitignore`, `README.md`, `docs/PROJECT_ARCHITECTURE.md`, `docs/AGENT_HANDOFF.md`.
  - Connected to `https://github.com/SauravVenu/RetinaGuard.git` on `main`.
  - Local toolchain verified: Python `3.14.11` (`pip 26.3`), Git `2.56.1.windows.2`, Node.js `v26.15.0` (`npm.cmd 11.21.3`).
- **Dependency Verification & Local Virtual Environment:**
  - Created gitignored `.venv` and installed minimal audit/test packages (`numpy 2.5.5`, `Pillow 13.0.0`, `matplotlib 3.11.2`, `pytest 9.2.0`).
  - Updated `requirements.txt` upper bounds for `Pillow` (`<14.0.0`) and `pytest` (`<10.0.0`) so local Python 3.14 installs cleanly while preserving Colab compatibility.
- **APTOS 2019 Dataset Audit Implementation:**
  - Created reusable audit module `ml/preprocessing/aptos_audit.py` (library + CLI) that inspects an existing APTOS `.zip` archive directly (without re-downloading or extracting GBs of PNGs) or an extracted directory:
    - Inspects archive inventory and confirms competition `test.csv` lacks ground-truth labels (internal train/val/test splits must come strictly from labelled `train.csv`).
    - Validates `train.csv` columns, missing IDs/labels, invalid grades, duplicate IDs, and verifies absence of patient-ID columns (explicitly avoiding false patient-level split claims).
    - Analyzes five-class ICDR severity distribution (`0–4`) and imbalance ratio.
    - Checks missing images, orphan images, corrupted/unreadable images (full pixel decode), dimensions, and color modes.
    - Detects exact duplicates (SHA-256) and perceptual near-duplicates (64-bit dHash + vectorized NumPy Hamming distance + Union-Find), flagging groups with conflicting diagnosis labels.
    - Generates `audit_report.json`, `class_distribution.png`, `dimension_distribution.png`, and `sample_grid.png` into gitignored `artifacts/audit/` (or configurable Colab/Drive path).
  - Created Colab-ready notebook `notebooks/01_aptos_dataset_audit.ipynb` with Google Drive mounting, automatic repo sync, configurable `APTOS_SOURCE_PATH` (reusing existing Colab ZIP/folder without re-downloading), structured audit output, and inline chart/sample rendering.
  - Created and executed local unit test suite `tests/test_aptos_audit.py` (`6 passed` via `.venv\Scripts\python.exe -m pytest tests/test_aptos_audit.py -v`) using synthetic fundus PNGs packed into temporary ZIP archives and directories, plus notebook JSON/AST syntax validation and CLI `--help` verification.

---

## Requires Execution in Google Colab

- Run `notebooks/01_aptos_dataset_audit.ipynb` in Google Colab against the existing APTOS 2019 ZIP archive (or Drive directory) to obtain real dataset counts, corruption status, resolution distribution, and exact/near-duplicate + label-conflict findings. Local tests verified the pipeline on synthetic ZIP archives only; real APTOS metrics have not yet been recorded.

---

## Blockers & Notes

- **No local code blockers.**
- **Local environment notes:**
  - PowerShell blocks `npm.ps1`; use `npm.cmd` in PowerShell for frontend commands.
  - Repository is public — keep `artifacts/`, `.venv/`, datasets, `.env`, and model weights strictly out of Git.

---

## Next Implementation Task

1. Run `notebooks/01_aptos_dataset_audit.ipynb` in Google Colab against the existing APTOS 2019 archive to capture the real dataset audit findings.
2. Implement the leakage-resistant stratified `train`/`val`/`test` split generator strictly from labelled APTOS `train.csv` (grouping exact & near-duplicates before splitting, enforcing split isolation and train-only stats/class weights) alongside the shared OpenCV fundus preprocessing and non-blocking image-quality heuristics (`ml/preprocessing/`).
