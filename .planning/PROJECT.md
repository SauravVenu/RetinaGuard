# RetinaGuard

## What This Is

RetinaGuard is an explainable diabetic retinopathy (DR) educational screening prototype that accepts retinal fundus images, evaluates image quality using OpenCV heuristics, predicts one of five DR severity grades (0–4 on the ICDR scale) using PyTorch EfficientNet models, flags low-confidence or high-uncertainty predictions, and generates Grad-CAM visual heatmaps explaining the model's focus. It pairs a Google Colab GPU training and evaluation workflow with a local FastAPI inference backend and a React/Next.js web interface. RetinaGuard is an educational screening prototype and is explicitly not a clinically validated diagnostic system.

## Core Value

Deliver an honest, leakage-free, explainable DR severity-grading prototype that prioritizes real-world generalization and transparent error reporting over inflated benchmark accuracy.

## Requirements

### Validated

- ✓ Repository directory layout (`backend/`, `frontend/`, `ml/{preprocessing,training,evaluation,explainability,inference}/`, `notebooks/`, `configs/`, `tests/`, `docs/`, `artifacts/`) — existing
- ✓ Git repository initialized on `main`, connected to `https://github.com/SauravVenu/RetinaGuard.git`, with verified `.gitignore` rules excluding datasets, credentials, `.env` files, caches, and large model weights — existing
- ✓ Architecture documentation (`docs/PROJECT_ARCHITECTURE.md`), handoff guide (`docs/AGENT_HANDOFF.md`), and minimal dependency manifests (`requirements.txt`, `frontend/package.json`) — existing

### Active

- [ ] Leakage-free APTOS 2019 dataset splitting using perceptual-hash near-duplicate grouping prior to stratified train/val/test partitioning
- [ ] Strict split isolation ensuring preprocessing/normalization statistics, class weights, and QWK threshold tuning are fit exclusively on training/validation splits and never on internal test or external datasets
- [ ] Fundus preprocessing pipeline (border cropping, lighting/contrast normalization, resizing) shared identically between Colab training and local inference
- [ ] OpenCV image-quality assessment heuristics (blur/Laplacian variance, brightness/exposure, circular fundus FOV check) that warn users on poor quality without blocking grading
- [ ] EfficientNet-B0/B2 training pipeline in Google Colab handling class imbalance (class-weighted / focal loss) and comparing standard classification vs ordinal / QWK-tuned threshold heads
- [ ] Comprehensive, honest evaluation reporting: accuracy, macro-F1, Quadratic Weighted Kappa (QWK), per-class precision/recall/F1, confusion matrix, failure-case analysis, and internal-vs-external generalization gap
- [ ] Ready-to-run external validation pipelines for IDRiD and Messidor-2 executed on whichever external dataset(s) are available in Colab/Drive without touching training/tuning
- [ ] Grad-CAM visual explainability overlay generation aligned with the target EfficientNet convolutional layer
- [ ] Confidence and uncertainty flagging (e.g., low top-class probability or high predictive entropy warning) returned alongside predicted grade and per-class probabilities
- [ ] Local FastAPI backend serving health check and single-image inference (`POST /predict`) using locally placed Colab-exported weights in `artifacts/`
- [ ] Local Next.js single-image screening UI displaying image upload, quality warnings, DR grade (0–4), confidence/uncertainty alerts, class probabilities, Grad-CAM heatmap overlay, and prominent non-clinical educational disclaimer
- [ ] Automated local tests covering preprocessing, quality heuristics, model/Grad-CAM shapes, and FastAPI endpoints using synthetic fundus images (zero APTOS dependency)

### Out of Scope

- Clinical diagnosis, medical device certification, or clinical triage deployment — strictly an educational screening prototype
- Re-downloading APTOS locally or committing datasets, model weights, `.env` files, or credentials to GitHub — APTOS stays in Colab/Drive and public repo hygiene is mandatory
- Separate learned image-quality classifier — OpenCV heuristics are fast, interpretable, and fit the 10-day timeline
- Heavy multi-backbone ensembles — impractical under free Google Colab GPU limits and unnecessary for an honest single-backbone prototype
- Free cloud deployment (Vercel/Render/HF Spaces) — deferred beyond v1; Day-10 target is a reliable localhost demo
- Batch uploads, built-in sample galleries, UI metrics dashboards, user authentication, or PDF report generation — excluded from v1 to stay focused on core ML honesty, explainability, and end-to-end single-image screening within 10 days

## Context

- **Colab-to-Local Workflow:** APTOS 2019 is already downloaded in Google Colab. Code is authored and versioned in the public `RetinaGuard` GitHub repository, pulled into Google Colab for GPU training/evaluation, and only lightweight exported artifacts (weights, config snapshot, evaluation JSONs) are downloaded into local gitignored `artifacts/` for FastAPI + Next.js inference.
- **External Validation Datasets:** IDRiD and Messidor-2 serve strictly as external validation benchmarks to measure domain shift; external validation code must be cleanly parameterized so it runs immediately on whichever dataset is present in Colab/Drive.
- **Local Workstation Environment:** Windows with Python `3.14.11` (`pip 26.3`), Git `2.56.1.windows.2`, and Node.js `v26.15.0` (`npm.cmd 11.21.3`; note PowerShell ExecutionPolicy blocks `npm.ps1`, so `npm.cmd` is used in PowerShell). Local Python ML wheels (notably PyTorch) should be verified for Python 3.14 compatibility or run in a compatible local environment if needed.
- **Repository Hygiene:** The GitHub repository (`https://github.com/SauravVenu/RetinaGuard.git`) is public. Existing files and structure must be preserved and reused rather than recreated unnecessarily.

## Constraints

- **Timeline**: 10 days end-to-end — forces disciplined scope, fast Colab iteration, and lightweight EfficientNet-B0/B2 backbones.
- **Compute & Budget**: Free Google Colab GPU and free tools only — avoid excessive multi-model ensembles or heavy hyperparameter grid searches.
- **Scientific Honesty & Anti-Leakage**: Perceptual-hash duplicate grouping on APTOS, strict train/val/test isolation, no tuning on test/external sets, and transparent reporting of per-class weaknesses and internal-vs-external drop.
- **Data Privacy & Public Repo Safety**: Never upload datasets (APTOS/IDRiD/Messidor-2), credentials, `.env` files, or large model weights to GitHub.
- **Reuse Existing Workspace**: Build directly on the existing directory layout, docs, and manifests without duplicating files.
- **Medical Safety Framing**: Prominently label UI, API metadata, and documentation as an educational screening prototype, not a clinically validated diagnostic tool.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Use OpenCV heuristics (blur, brightness/exposure, fundus FOV) that warn rather than hard-reject | Fast, interpretable, fits 10-day timeline, and avoids blocking users while still surfacing poor input quality | — Pending |
| Build parameterized external validation pipelines for IDRiD & Messidor-2; run on whichever is available in Colab/Drive | Keeps evaluation honest and unblocked if Messidor-2 access approval lags within the 10-day window | — Pending |
| EfficientNet-B0/B2 with class-weighted/focal loss + QWK-tuned thresholds / ordinal head comparison | Strong accuracy-to-compute ratio on free Colab GPUs while directly addressing DR ordinal structure and class imbalance | — Pending |
| Perceptual-hash duplicate grouping before stratified APTOS split + strict split isolation | Prevents known APTOS near-duplicate leakage and overly optimistic validation metrics | — Pending |
| Include confidence / uncertainty flagging alongside Grad-CAM overlays | Supports honest educational screening by signaling ambiguous cases rather than presenting every prediction as certain | — Pending |
| Target localhost FastAPI + Next.js single-image screening UI for Day 10 | Delivers a complete, inspectable end-to-end prototype without spending limited timeline on cloud ops | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-12-14 after initialization*
