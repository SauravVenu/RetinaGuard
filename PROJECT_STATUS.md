# RetinaGuard — Project Status

**Last Updated:** 2026-12-14  
**Active Branch:** `phase-1/verified-dedup-splits` (not merged to `main`; awaiting user approval after Colab real-dataset runs)  
**Overall Engineering Status:** Phases 1–9 Codebase, Tests & Documentation Implemented; Real Colab GPU Dataset Runs Pending

---

## Phase-by-Phase Status (Distinguishing Implemented vs Executed vs Real-Data Validated)

| Phase | Code Implemented | Locally Tested (Synthetic / Integration) | Real Colab Dataset / GPU Validated |
| --- | --- | --- | --- |
| **1. Dataset Preparation & Validation** | Yes (`aptos_audit.py`, `colab_data.py`, `fundus.py`, `quality.py`, `dedup.py`, `isolation.py`, `splits.py`, `phase1_closure.py`, Notebooks 01 & 02; Notebook 02 Cell 6 safeguard preserved at `DUPLICATE_GROUPING_VALIDATED = False`) | Yes (`31 passed` across Phase 1 synthetic suites + automated `phase1_closure` validator) | **BLOCKED (Evidence Logged, Colab-Disk Files Unrecovered)** — Real APTOS audit outputs, 3 original SHA-256-verified audit charts (`artifacts/audit/*.png`), two-stage dedup diagnostics (`133` multi-image groups / `274` images, max size `4`, `37` label conflicts), reconciled splits (`2,618 / 518 / 526` across `3,521` unique groups; duplicate-group-aware, not patient-level), train-only weights & RGB stats are documented in `docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md`; still missing: `audit_report.json`, 5 ID-only `manifests/splits/` files, 5 runtime `artifacts/splits/` files, and 3 visual-inspection PNGs (root cause of empty Notebook 02 Cells 5 & 8 outputs fixed in `aptos_audit.py`) |
| **2. Model Development** | Yes (`ml/training/model.py`, `transforms.py`, `dataset.py`, `configs/model_training.yaml`) | Yes (`test_phase2_model.py`: 3/3 passed) | Ready for Colab GPU |
| **3. Model Training & Optimisation** | Yes (`ml/training/trainer.py`, Notebook 03) | Yes (1-epoch train + checkpoint resume verified on synthetic ZIP) | **Pending** (run Notebook 03 on Colab GPU) |
| **4. Evaluation & External Validation** | Yes (`ml/evaluation/metrics.py`, `evaluator.py`, `external.py`) | Yes (internal test + synthetic IDRiD + unavailable Messidor-2 verified) | **Pending** (real APTOS test + accessible IDRiD/Messidor-2 in Colab) |
| **5. Explainable AI (Grad-CAM)** | Yes (`ml/explainability/gradcam.py`) | Yes (hook lifecycle, 224×224 overlay, 3-panel PNG verified) | **Pending** (real trained checkpoint visuals in Colab) |
| **6. Final Model Selection** | Yes (`ml/evaluation/model_selection.py`, `ml/inference/predictor.py`) | Yes (selection metadata + freezing verified) | **Pending** (selection over real trained checkpoint) |
| **7. Application Development** | Yes (`backend/main.py`, `backend/schemas.py`, `frontend/` Next.js TypeScript UI) | Yes (FastAPI `/health`, `/predict`, Grad-CAM, invalid rejections; Next.js `npm run build` passed) | Needs downloaded Colab `final_efficientnet_b0.pt` for real screening |
| **8. Integration, Testing & Demo** | Yes (`tests/test_phase7_8_backend_integration.py`, `.env.example`, startup docs) | Yes (end-to-end backend + frontend production build verified) | Live demo ready locally once checkpoint placed in `artifacts/selected_model/` |
| **9. Research & Documentation** | Yes (`docs/RESEARCH_AND_EVALUATION_REPORT.md`, `docs/DEDUP_THRESHOLD_CALIBRATION.md`, `README.md`, `PROJECT_STATUS.md`) | Verified consistent with actual code & observed results | Update metrics tables once Colab GPU runs finish |

---

## Verified Local Test & Build Evidence

- Phase 1 tests (`tests/test_aptos_audit.py`, `test_colab_data.py`, `test_dedup_calibration.py`, `test_preprocessing_and_quality.py`, `test_splits_and_isolation.py`, `test_phase1_closure.py`): **31 passed**
- Phase 2–6 PyTorch/training/evaluation/Grad-CAM/selection tests (`tests/test_phase2_model.py`, `tests/test_phase3_to_6_pipeline.py`): **6 passed**
- Phase 7–8 FastAPI backend integration test (`tests/test_phase7_8_backend_integration.py`): **1 passed** (`/health`, valid PNG 5-class normalized probabilities + decodable 224×224 Grad-CAM PNG, blurry non-blocking warning, 400 rejection on text/corrupted/empty uploads)
- Frontend build (`npm.cmd --prefix frontend run build`): **Passed** (Next.js `14.2.35`, zero TypeScript/lint/build errors, static route `/` `3.77 kB`)

---

## Remaining Blockers Requiring User / Colab Action

1. **Google Colab execution (real APTOS 2019 GPU runs):** Chrome remote debugging was unavailable locally, so Colab notebooks could not be auto-run from this machine.
   - Open `notebooks/02_aptos_splits_and_preprocessing.ipynb` (branch `phase-1/verified-dedup-splits`) in Google Colab with `KAGGLE_API_TOKEN` enabled and click **Run all** to inspect real 3,662-row duplicate groups and export `manifests/splits/` (`train_ids.csv`, `val_ids.csv`, `test_ids.csv`, `split_config_snapshot.yaml`, `dataset_metadata.json`).
   - Open `notebooks/03_train_evaluate_gradcam.ipynb` in Google Colab with a **GPU runtime** and click **Run all** to train EfficientNet-B0, evaluate internal test + available external IDRiD/Messidor-2 datasets, generate Grad-CAM examples, and download `artifacts/selected_model/final_efficientnet_b0.pt` to your local `artifacts/selected_model/` folder.
2. **External datasets (IDRiD & Messidor-2):** Provide local Colab paths (`IDRID_CSV`, `IDRID_IMAGES_DIR`, `MESSIDOR2_CSV`, `MESSIDOR2_IMAGES_DIR`) in Notebook 03 Cell 5 if available; otherwise the pipeline honestly records `"status": "unavailable"`.
3. **Merge to `main`:** Do not merge `phase-1/verified-dedup-splits` into `main` until you review and approve.
