# Requirements: RetinaGuard

**Defined:** 2026-12-14
**Core Value:** Deliver an honest, leakage-free, explainable DR severity-grading prototype that prioritizes real-world generalization and transparent error reporting over inflated benchmark accuracy.

## v1 Requirements

Requirements for the 10-day initial release (localhost demo + Colab GPU training/evaluation). Each maps to roadmap phases.

### Data & Preprocessing

- [ ] **DATA-01**: Dataset splitter reads the labelled APTOS 2019 `train.csv` (since public competition test labels are unavailable) and groups perceptual-hash near-duplicates prior to stratified train/val/test partitioning so no near-duplicate pair crosses split boundaries
- [ ] **DATA-02**: Training and evaluation pipelines enforce strict split isolation so normalization statistics and class weights are fit exclusively on the training split (and model selection uses only validation), never touching the held-out labelled APTOS test split or external datasets
- [ ] **DATA-03**: Shared OpenCV fundus preprocessing pipeline performs border cropping, lighting/contrast normalization, and resizing identically across Colab training and local inference
- [ ] **DATA-04**: OpenCV image-quality assessor evaluates blur (Laplacian variance), brightness/exposure, and circular fundus FOV, returning actionable quality warnings without blocking grading

### Modeling & Honest Evaluation

- [ ] **ML-01**: Reproducible Google Colab training pipeline trains a primary EfficientNet-B0 five-class classifier with class-imbalance handling (class-weighted or focal loss), fixed seeds, YAML configs, and checkpoint export to Colab/Drive (never Git)
- [ ] **ML-02**: Validation-driven model selection saves the best EfficientNet-B0 checkpoint strictly on the internal validation split, with modular config hooks supporting optional EfficientNet-B2, ordinal, or QWK-threshold experiments only if time and GPU budget permit
- [ ] **ML-03**: Internal evaluation pipeline reports accuracy, macro-F1, Quadratic Weighted Kappa (QWK), per-class precision/recall/F1, confusion matrix, and failure-case inspection artifacts strictly on our held-out labelled test split derived from APTOS `train.csv`
- [ ] **ML-04**: Parameterized external validation scripts keep IDRiD and Messidor-2 completely independent of training and model selection, evaluate whichever dataset is accessible with usable labels, and report external metrics separately alongside the internal-vs-external gap without tuning on external data

### Explainability & Uncertainty

- [ ] **XAI-01**: Grad-CAM module computes target-layer spatial attributions for the EfficientNet backbone and renders an aligned OpenCV heatmap overlay on the preprocessed fundus image
- [ ] **XAI-02**: Inference module computes top-class confidence and predictive entropy to emit explicit low-confidence / high-uncertainty warnings alongside the 5-class probability distribution

### Prototype Application & Verification

- [ ] **APP-01**: Local FastAPI service exposes `GET /health` and `POST /predict`, validates uploaded fundus images, loads Colab-exported weights and config from gitignored `artifacts/`, and returns quality warnings, DR grade (0–4), probabilities, uncertainty flag, Grad-CAM overlay, and educational disclaimer
- [ ] **APP-02**: Local Next.js single-image screening UI lets a user upload a retinal fundus image and inspect quality warnings, predicted DR grade (0–4), confidence/uncertainty alerts, per-class probabilities, Grad-CAM heatmap overlay, and a prominent non-clinical educational disclaimer
- [ ] **APP-03**: Local automated `pytest` test suite verifies preprocessing, image-quality heuristics, model forward pass, Grad-CAM output shapes, uncertainty flags, and FastAPI endpoints using synthetic images with zero dependency on APTOS files

## v2 Requirements

Deferred beyond the 10-day v1 milestone. Tracked for future iterations.

### Demo & Reporting Enhancements

- **DEMO-01**: Built-in public/synthetic sample fundus gallery for one-click live demo testing
- **DEMO-02**: In-app model evaluation dashboard visualizing APTOS vs external metrics and confusion matrices
- **DEMO-03**: Downloadable screening summary export (JSON/PNG/PDF)

### Optional ML Experiments (Time & GPU Permitting)

- **EXP-01**: EfficientNet-B2 backbone comparison against the primary EfficientNet-B0 baseline
- **EXP-02**: Ordinal classification and QWK-based threshold tuning compared against the primary five-class classifier

### Deployment & Quality Improvements

- **DEPL-01**: Free cloud deployment (Next.js on Vercel + FastAPI on Hugging Face Spaces / Render)
- **QUAL-01**: Learned lightweight image-quality classifier benchmarked against OpenCV heuristics

## Out of Scope

Explicitly excluded to protect the 10-day timeline, scientific honesty, and repository safety.

| Feature | Reason |
|---------|--------|
| Clinical diagnosis or medical device certification | RetinaGuard is strictly an educational screening prototype, not clinically validated |
| Downloading APTOS locally or committing datasets/weights/secrets to GitHub | APTOS already resides in Colab; repository is public and must stay clean of data, weights, and secrets |
| Multi-backbone ensembles | Exceeds free Google Colab GPU budget and adds complexity without improving single-model explainability |
| User accounts, authentication, or patient database storage | Unnecessary for a stateless local educational screening prototype and introduces PHI/privacy risk |
| Batch upload workflows | Single-image screening is sufficient for v1 inspection and keeps UI/API scope tight for 10 days |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Pending |
| DATA-02 | Phase 1 | Pending |
| DATA-03 | Phase 1 | Pending |
| DATA-04 | Phase 1 | Pending |
| ML-01 | Phase 2 | Pending |
| ML-02 | Phase 2 | Pending |
| ML-03 | Phase 2 | Pending |
| ML-04 | Phase 2 | Pending |
| XAI-01 | Phase 3 | Pending |
| XAI-02 | Phase 3 | Pending |
| APP-01 | Phase 3 | Pending |
| APP-02 | Phase 4 | Pending |
| APP-03 | Phase 3 | Pending |

**Coverage:**
- v1 requirements: 13 total
- Mapped to phases: 13
- Unmapped: 0 ✓

---
*Requirements defined: 2026-12-14*
*Last updated: 2026-12-14 after roadmap approval corrections*
