# RetinaGuard — Project Status

**Last Updated:** 2026-12-15  
**Active Branch:** `phase-3/real-aptos-training` (branched from `phase-2/model-development`; not merged to `main`)  
**Overall Engineering Status:** Phase 1 & 2 Code/Tests Complete; Phase 3 Real-Training Preflight & Resumable Runner Prepared (Strictly Gated on Phase 1 Validator + Real APTOS Dataset + GPU)

---

## Phase-by-Phase Status (Distinguishing Implemented vs Executed vs Real-Data Validated)

| Phase | Code Implemented | Locally Tested (Synthetic / Integration) | Real Colab Dataset / GPU Validated |
| --- | --- | --- | --- |
| **1. Dataset Preparation & Validation** | **Code & Methodology Complete** (`aptos_audit.py`, `colab_data.py`, `fundus.py`, `quality.py`, `dedup.py`, `isolation.py`, `splits.py`, `phase1_closure.py`, Notebooks 01 & 02; Notebook 02 Cell 6 safeguard preserved at `DUPLICATE_GROUPING_VALIDATED = False`) | Yes (`32 passed` across 6 Phase 1 test suites + strict `phase1_closure --validate-only` guard) | **Closed (Code & Methodology); 14 Runtime Deliverables Outstanding** — Real APTOS audit outputs, 3 SHA-256-verified audit charts (`artifacts/audit/*.png`), two-stage dedup diagnostics (`133` multi-image groups / `274` images, max size `4`, `37` label conflicts), reconciled splits (`2,618 / 518 / 526` across `3,521` unique groups; duplicate-group-aware, not patient-level), train-only weights & RGB stats are logged in `docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md`; **outstanding (not committed):** `audit_report.json`, 5 ID-only `manifests/splits/` files, 5 runtime `artifacts/splits/` files, and 3 visual-inspection PNGs |
| **2. Model Development** | **Code & Tests Complete** (`ml/training/{model,transforms,dataset,trainer}.py`, `ml/evaluation/{metrics,evaluator}.py`, `configs/model_training.yaml`, Notebook 03; enforces Phase 1 manifest isolation, no silent split generation, full experiment tracking, and AMP/early-stopping resume) | Yes (`test_phase2_model.py`: 8/8 passed; `test_phase3_to_6_pipeline.py`: 3/3 passed on synthetic fixtures) | **Pending Real Data & GPU** (`check_training_readiness()` reports missing `manifests/splits/`, no local APTOS archive, no local CUDA GPU) |
| **3. Model Training & Optimisation** | **Prepared & Strictly Gated** (`ml/training/trainer.py`, `ml/training/phase3_runner.py`, Notebook 03; preflight enforces strict Phase 1 validator, APTOS integrity, GPU/storage check, resumable `last_checkpoint.pt`, and no silent split regeneration) | Yes (`test_phase3_preflight.py`: 3/3 passed; synthetic train + resume verified) | **Not Started (Gated)** — Refuses to run until Phase 1 strict validator passes and real APTOS + Colab GPU are attached |
| **4. Evaluation & External Validation** | Yes (`ml/evaluation/metrics.py`, `evaluator.py`, `external.py`) | Yes (internal test + synthetic IDRiD + unavailable Messidor-2 verified) | **Pending** (real APTOS test + accessible IDRiD/Messidor-2 in Colab) |
| **5. Explainable AI (Grad-CAM)** | Yes (`ml/explainability/gradcam.py`) | Yes (hook lifecycle, 224×224 overlay, 3-panel PNG verified) | **Pending** (real trained checkpoint visuals in Colab) |
| **6. Final Model Selection** | Yes (`ml/evaluation/model_selection.py`, `ml/inference/predictor.py`) | Yes (selection metadata + freezing verified) | **Pending** (selection over real trained checkpoint) |
| **7. Application Development** | Yes (`backend/main.py`, `backend/schemas.py`, `frontend/` Next.js TypeScript UI) | Yes (FastAPI `/health`, `/predict`, Grad-CAM, invalid rejections; Next.js `npm run build` passed) | Needs downloaded Colab `final_efficientnet_b0.pt` for real screening |
| **8. Integration, Testing & Demo** | Yes (`tests/test_phase7_8_backend_integration.py`, `.env.example`, startup docs) | Yes (end-to-end backend + frontend production build verified) | Live demo ready locally once checkpoint placed in `artifacts/selected_model/` |
| **9. Research & Documentation** | Yes (`docs/RESEARCH_AND_EVALUATION_REPORT.md`, `docs/DEDUP_THRESHOLD_CALIBRATION.md`, `README.md`, `PROJECT_STATUS.md`) | Verified consistent with actual code & observed results | Update metrics tables once Colab GPU runs finish |

---

## Verified Local Test & Build Evidence

- Phase 1 tests (`tests/test_aptos_audit.py`, `test_colab_data.py`, `test_dedup_calibration.py`, `test_preprocessing_and_quality.py`, `test_splits_and_isolation.py`, `test_phase1_closure.py`): **32 passed**
- Phase 2–6 PyTorch/model/training/evaluation/Grad-CAM/selection tests (`tests/test_phase2_model.py`, `tests/test_phase3_to_6_pipeline.py`): **11 passed** (strictly synthetic fixtures; separated from real GPU training)
- Phase 7–8 FastAPI backend integration test (`tests/test_phase7_8_backend_integration.py`): **1 passed** (`/health`, valid PNG 5-class normalized probabilities + decodable 224×224 Grad-CAM PNG, blurry non-blocking warning, 400 rejection on text/corrupted/empty uploads)
- Frontend build (`npm.cmd --prefix frontend run build`): **Passed** (Next.js `14.2.35`, zero TypeScript/lint/build errors, static route `/` `3.77 kB`)

---

## Outstanding Deliverables & Next-Phase Prerequisites

1. **Phase 1 Outstanding Runtime Deliverables (14 files not committed — Colab runtime reset):** Phase 1 is closed from a **code and methodology** standpoint (all pipelines, safeguards, recovery notebooks, recovered audit charts, evidence report, and 32 Phase 1 tests complete; strict `phase1_closure --validate-only` intentionally preserved unweakened). The following 14 runtime-generated files remain outstanding until exported from a Colab APTOS run:
   - `artifacts/audit/audit_report.json`
   - `manifests/splits/{train_ids.csv,val_ids.csv,test_ids.csv,split_config_snapshot.yaml,dataset_metadata.json}`
   - `artifacts/splits/{all_splits.csv,train.csv,val.csv,test.csv,split_summary.json}`
   - `artifacts/splits/{visual_largest_duplicate_groups.png,visual_label_conflict_groups.png,visual_preprocess_quality_preview.png}`
2. **Phase 2–6 Colab GPU Execution:** Ready to begin Phase 2 verification and Colab GPU training (`notebooks/03_train_evaluate_gradcam.ipynb`) once APTOS manifests are attached in Colab; external datasets (`IDRiD` / `Messidor-2`) remain independent and optional (`"status": "unavailable"` if not attached).
3. **Merge to `main`:** Do not merge `phase-1/verified-dedup-splits` into `main` until explicitly approved.
