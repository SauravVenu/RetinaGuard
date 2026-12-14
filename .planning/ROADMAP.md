# Roadmap: RetinaGuard

## Overview

RetinaGuard delivers an honest, leakage-free, explainable diabetic retinopathy (DR) educational screening prototype in four vertical MVP slices tailored to a 10-day timeline. Phase 1 establishes perceptual-hash leakage-free APTOS splitting, strict split isolation, shared OpenCV fundus preprocessing, and non-blocking image-quality warnings. Phase 2 executes reproducible EfficientNet-B0/B2 training in Google Colab with class imbalance handling, 5-class vs ordinal/QWK head comparison, honest internal evaluation, and parameterized external validation for IDRiD and Messidor-2. Phase 3 wraps the exported weights in Grad-CAM visual explainability, predictive uncertainty flagging, a local FastAPI inference service, and a synthetic-image `pytest` suite. Phase 4 delivers the local Next.js single-image screening interface with quality warnings, grade and probability breakdown, Grad-CAM overlay, and prominent non-clinical educational disclaimers.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3, 4): Planned milestone work
- Decimal phases (e.g., 2.1): Urgent insertions (marked with INSERTED)

- [ ] **Phase 1: Leakage-Free Data Pipeline & Quality-Checked Preprocessing** - Perceptual-hash duplicate grouping, strict split isolation, shared OpenCV fundus preprocessing, and non-blocking image-quality heuristics
- [ ] **Phase 2: Colab EfficientNet Training & Honest Internal/External Evaluation** - Seeded Colab EfficientNet-B0/B2 training with imbalance handling, 5-class vs ordinal/QWK comparison, APTOS test metrics, and IDRiD/Messidor-2 external validation
- [ ] **Phase 3: Grad-CAM Explainability, Uncertainty Flagging & FastAPI Service** - Aligned Grad-CAM overlays, confidence/entropy uncertainty warnings, local FastAPI screening API, and synthetic-image automated tests
- [ ] **Phase 4: Next.js Single-Image Screening UI & Localhost Demo** - Local Next.js interface for fundus upload, quality alerts, grade 0–4 probabilities, Grad-CAM inspection, and educational disclaimers

## Phase Details

### Phase 1: Leakage-Free Data Pipeline & Quality-Checked Preprocessing
**Goal:** Deliver deterministic OpenCV fundus preprocessing, non-blocking image-quality warnings, and perceptual-hash-grouped, leak-free APTOS 2019 split manifests shared cleanly between local code and Colab.
**Mode:** mvp
**Depends on:** Nothing (first phase)
**Requirements:** [DATA-01, DATA-02, DATA-03, DATA-04]
**Success Criteria** (what must be TRUE):
  1. Perceptual-hash grouping clusters near-duplicate APTOS images before stratified splitting and asserts zero duplicate-group overlap across train, validation, and test manifests.
  2. Split-isolation utilities compute normalization statistics and class weights strictly from the training split and fail loudly if any ID overlaps val, test, or external sets.
  3. Shared OpenCV preprocessing crops black fundus borders, applies lighting/contrast normalization, and resizes deterministically across local Python and Colab.
  4. Image-quality assessment flags blurry (Laplacian variance), over/under-exposed, or invalid-FOV fundus images with structured warnings without blocking downstream grading.
**Plans:** TBD

Plans:
- [ ] 01-01: Perceptual-hash duplicate grouping and leakage-free stratified APTOS split generator with isolation checks
- [ ] 01-02: Shared OpenCV fundus preprocessing and non-blocking image-quality heuristics with synthetic unit tests

### Phase 2: Colab EfficientNet Training & Honest Internal/External Evaluation
**Goal:** Train reproducible EfficientNet-B0/B2 DR models in Google Colab handling class imbalance, compare 5-class vs ordinal/QWK-tuned heads on validation, export lightweight artifacts outside Git, and produce honest internal and external evaluation reports.
**Mode:** mvp
**Depends on:** Phase 1
**Requirements:** [ML-01, ML-02, ML-03, ML-04]
**Success Criteria** (what must be TRUE):
  1. A thin Google Colab notebook pulls the GitHub repo, reads the existing Colab APTOS path without re-downloading, trains seeded EfficientNet-B0/B2 from YAML configs with class-weighted or focal loss, and exports weights + config snapshot outside Git.
  2. Validation experiments compare a standard 5-class head against an ordinal / QWK-tuned threshold head and select the best-generalizing formulation strictly on the validation split.
  3. Internal evaluation reports accuracy, macro-F1, Quadratic Weighted Kappa (QWK), per-class precision/recall/F1, confusion matrix, and failure-case inspection artifacts on the held-out APTOS test split.
  4. Parameterized external validation scripts evaluate frozen exported models on whichever of IDRiD and/or Messidor-2 is present in Colab/Drive and report the internal-vs-external generalization gap without tuning on external data.
**Plans:** TBD

Plans:
- [ ] 02-01: Modular PyTorch EfficientNet training pipeline, imbalance losses, ordinal/QWK head comparison, and thin Colab training notebook
- [ ] 02-02: Honest internal evaluation suite (metrics, confusion matrix, failure cases) and parameterized IDRiD/Messidor-2 external validation runner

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
