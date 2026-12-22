# Roadmap: RetinaGuard

## Overview

RetinaGuard delivers an honest, leakage-free, explainable diabetic retinopathy (DR) educational screening prototype in four vertical MVP slices tailored to a 10-day timeline. Phase 1 establishes perceptual-hash leakage-resistant stratified train/validation/test splitting strictly from the labelled APTOS 2019 `train.csv` (since public competition test labels are unavailable), strict split isolation, shared OpenCV fundus preprocessing, and non-blocking image-quality warnings. Phase 2 executes reproducible primary EfficientNet-B0 five-class training in Google Colab with class-imbalance handling (keeping EfficientNet-B2 and ordinal/QWK-threshold approaches as optional experiments), honest internal evaluation on our held-out labelled APTOS test split, and completely independent external validation for whichever of IDRiD / Messidor-2 is accessible with usable labels. Phase 3 wraps the exported weights in Grad-CAM visual explainability, predictive uncertainty flagging, a local FastAPI inference service, and a synthetic-image `pytest` suite. Phase 4 delivers the local Next.js single-image screening interface with quality warnings, grade and probability breakdown, Grad-CAM overlay, and prominent non-clinical educational disclaimers.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3, 4): Planned milestone work
- Decimal phases (e.g., 2.1): Urgent insertions (marked with INSERTED)

- [ ] **Phase 1: Leakage-Free Data Pipeline & Quality-Checked Preprocessing** - Perceptual-hash duplicate grouping on labelled APTOS `train.csv`, strict split isolation, shared OpenCV fundus preprocessing, and non-blocking image-quality heuristics
- [ ] **Phase 2: Colab EfficientNet Training & Honest Internal/External Evaluation** - Seeded Colab primary EfficientNet-B0 five-class training with imbalance handling (B2 & ordinal/QWK optional), held-out labelled APTOS test evaluation, and independent IDRiD/Messidor-2 external validation
- [ ] **Phase 3: Grad-CAM Explainability, Uncertainty Flagging & FastAPI Service** - Aligned Grad-CAM overlays, confidence/entropy uncertainty warnings, local FastAPI screening API, and synthetic-image automated tests
- [ ] **Phase 4: Next.js Single-Image Screening UI & Localhost Demo** - Local Next.js interface for fundus upload, quality alerts, grade 0–4 probabilities, Grad-CAM inspection, and educational disclaimers

## Phase Details

### Phase 1: Leakage-Free Data Pipeline & Quality-Checked Preprocessing
**Goal:** Deliver deterministic OpenCV fundus preprocessing, non-blocking image-quality warnings, and perceptual-hash-grouped, leakage-resistant stratified train/validation/test manifests derived strictly from the labelled APTOS 2019 `train.csv` and shared cleanly between local code and Colab.
**Mode:** mvp
**Depends on:** Nothing (first phase)
**Requirements:** [DATA-01, DATA-02, DATA-03, DATA-04]
**Success Criteria** (what must be TRUE):
  1. Perceptual-hash grouping clusters near-duplicate images from the labelled APTOS 2019 `train.csv` (public competition test labels are unavailable) before stratified train/val/test splitting and asserts zero duplicate-group overlap across splits.
  2. Split-isolation utilities compute normalization statistics and class weights strictly from the training split and fail loudly if any ID overlaps validation, held-out labelled test, or external sets.
  3. Shared OpenCV preprocessing crops black fundus borders, applies lighting/contrast normalization, and resizes deterministically across local Python and Colab.
  4. Image-quality assessment flags blurry (Laplacian variance), over/under-exposed, or invalid-FOV fundus images with structured warnings without blocking downstream grading.
**Plans:** TBD

Plans:
- [ ] 01-01: Perceptual-hash duplicate grouping and leakage-resistant stratified APTOS `train.csv` split generator with isolation checks
- [ ] 01-02: Shared OpenCV fundus preprocessing and non-blocking image-quality heuristics with synthetic unit tests

### Phase 2: Colab EfficientNet Training & Honest Internal/External Evaluation
**Goal:** Train a reproducible primary EfficientNet-B0 five-class DR classifier in Google Colab handling class imbalance (keeping EfficientNet-B2 and ordinal/QWK approaches as optional experiments), export lightweight artifacts outside Git, and report honest internal evaluation on our held-out labelled APTOS test split plus completely independent external validation on whichever of IDRiD / Messidor-2 is accessible with usable labels.
**Mode:** mvp
**Depends on:** Phase 1
**Requirements:** [ML-01, ML-02, ML-03, ML-04]
**Success Criteria** (what must be TRUE):
  1. A thin Google Colab notebook pulls the GitHub repo, reads the existing Colab APTOS path without re-downloading, trains a seeded primary EfficientNet-B0 five-class classifier from YAML configs with class-weighted or focal loss, and exports weights + config snapshot outside Git.
  2. Model selection runs strictly on the internal validation split; optional EfficientNet-B2 or ordinal/QWK-threshold experiments remain config-driven and non-blocking if time and GPU budget permit.
  3. Internal evaluation reports accuracy, macro-F1, Quadratic Weighted Kappa (QWK), per-class precision/recall/F1, confusion matrix, and failure-case inspection artifacts strictly on our held-out labelled test split derived from APTOS `train.csv`.
  4. Parameterized external validation scripts keep IDRiD and Messidor-2 completely independent of training and model selection, evaluate whichever dataset is accessible with usable labels, and report external performance separately without tuning on external data.
**Plans:** TBD

Plans:
- [ ] 02-01: Modular PyTorch primary EfficientNet-B0 five-class training pipeline, imbalance losses, optional experiment config hooks, and thin Colab training notebook
- [ ] 02-02: Honest internal evaluation suite (held-out labelled APTOS test split) and independent IDRiD/Messidor-2 external validation runner

### Phase 3: Grad-CAM Explainability, Uncertainty Flagging & FastAPI Service
**Goal:** Expose a tested local FastAPI inference service backed by Colab-exported weights that returns quality warnings, DR grade (0–4), probabilities, confidence/uncertainty flags, aligned Grad-CAM heatmap overlays, and educational disclaimers.
**Mode:** mvp
**Depends on:** Phase 2
**Requirements:** [XAI-01, XAI-02, APP-01, APP-03]
**Success Criteria** (what must be TRUE):
  1. Grad-CAM computes spatial attributions from the target EfficientNet convolutional layer and produces an aligned OpenCV heatmap overlay on the preprocessed fundus image.
  2. Inference computes top-class confidence and predictive entropy and raises explicit low-confidence / high-uncertainty warnings alongside the 5-class probability distribution.
  3. Local FastAPI (`GET /health`, `POST /predict`) validates image uploads, loads exported weights and config from gitignored `artifacts/`, and returns the complete structured screening response with an educational disclaimer.
  4. Local `pytest` test suite passes end-to-end on synthetic fundus images covering preprocessing, quality heuristics, model/Grad-CAM shapes, uncertainty flags, and FastAPI endpoints with zero APTOS dependency.
**Plans:** TBD

Plans:
- [ ] 03-01: Grad-CAM heatmap synthesis, confidence/entropy uncertainty flagging, and unified inference pipeline
- [ ] 03-02: FastAPI inference backend (`GET /health`, `POST /predict`) and synthetic-image `pytest` verification suite

### Phase 4: Next.js Single-Image Screening UI & Localhost Demo
**Goal:** Deliver a local Next.js single-image screening web interface connected to FastAPI so a user can upload a fundus image and inspect quality warnings, DR grade (0–4), uncertainty alerts, class probabilities, Grad-CAM overlay, and prominent non-clinical disclaimers.
**Mode:** mvp
**UI hint:** yes
**Depends on:** Phase 3
**Requirements:** [APP-02]
**Success Criteria** (what must be TRUE):
  1. User can upload a retinal fundus image in the local Next.js UI and receive live screening predictions from FastAPI with clear loading and error handling.
  2. Screening results clearly display OpenCV image-quality warnings, predicted DR grade (0–4), confidence/uncertainty alert banner, and 5-class probability bars.
  3. User can visually inspect the fundus image alongside or overlaid with the Grad-CAM heatmap returned by the backend.
  4. Prominent non-clinical educational prototype disclaimers are displayed consistently across the interface.
**Plans:** TBD

Plans:
- [ ] 04-01: Next.js single-image fundus upload, FastAPI integration, results breakdown, Grad-CAM viewer, and localhost demo verification

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Leakage-Free Data Pipeline & Quality-Checked Preprocessing | 0/2 | Not started | - |
| 2. Colab EfficientNet Training & Honest Internal/External Evaluation | 0/2 | Not started | - |
| 3. Grad-CAM Explainability, Uncertainty Flagging & FastAPI Service | 0/2 | Not started | - |
| 4. Next.js Single-Image Screening UI & Localhost Demo | 0/1 | Not started | - |

---

## Post-MVP Extended Delivery (Phases 5–11)

> Historical note: The original 4-phase MVP roadmap above is preserved for archival traceability. Subsequent production engineering and ML research milestones progressed through Phases 5–11.

- [x] **Phases 5–10:** Grad-CAM explainability, FastAPI + Next.js full-stack integration, multi-hospital Doctor ID authentication, Supabase PostgreSQL + forced RLS + private storage, Render Docker & Vercel production deployment, and Render 512 MiB memory stability hotfix.
- [x] **Phase 11: Controlled ML Improvement, Diagnostic External Validation & Candidate Freeze (Completed 2026-12-22)**
  - Completed controlled APTOS `train`/`val` experiments **E1** (`224×224`, Macro-F1 `0.7296`), **E2** (`224×224` + ordinal hybrid loss, Macro-F1 `0.7169`), and **E3** (`300×300`, Macro-F1 `0.7304`) alongside frozen **Baseline V1** (`0.6984`).
  - Completed frozen diagnostic external validation on the audited clean IDRiD Testing Set (`n = 102`): Baseline V1 (`Macro-F1 = 0.3566`, `QWK = 0.6027`), E1 (`0.3743`, `0.6459`), E3 (`0.4454`, `0.6821`).
  - **Frozen Candidate Decision:** Primary experimental candidate **E3 (`300×300`)**, backup **E1 (`224×224`)**, E2 not selected, Baseline V1 preserved as permanent historical reference. No production promotion performed; independent Messidor-2 validation remains pending official access/licensing.
  - Full report: `docs/PHASE11_FINAL_REPORT.md`.
