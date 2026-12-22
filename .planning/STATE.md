# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-12-14)

**Core value:** Deliver an honest, leakage-free, explainable DR severity-grading prototype that prioritizes real-world generalization and transparent error reporting over inflated benchmark accuracy.
**Current focus:** Phase 1 — Leakage-Free Data Pipeline & Quality-Checked Preprocessing

## Current Position

Phase: 1 of 4 (Leakage-Free Data Pipeline & Quality-Checked Preprocessing)
Plan: 0 of 2 in current phase
Status: Planning
Last activity: 2026-12-14 — Roadmap & requirements updated with approval corrections; planning Phase 1

Progress: [░░░░░░░░░░] 0%

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: - min
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| 1. Data & Preprocessing | 0/2 | - | - |
| 2. Colab Training & Eval | 0/2 | - | - |
| 3. XAI & FastAPI | 0/2 | - | - |
| 4. Next.js Demo UI | 0/1 | - | - |

**Recent Trend:**
- Last 5 plans: -
- Trend: -

*Updated after each plan completion*

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- [Init]: OpenCV heuristics (blur, brightness/exposure, fundus FOV) warn on poor quality without blocking grading.
- [Init]: Perceptual-hash duplicate grouping strictly on labelled APTOS `train.csv` (public test labels unavailable) to create held-out train/val/test splits.
- [Init]: Primary EfficientNet-B0 five-class classifier in Colab with class-weighted/focal loss (EfficientNet-B2 & ordinal/QWK approaches optional).
- [Init]: Independent external validation scripts for IDRiD & Messidor-2, evaluated on whichever is accessible with usable labels and reported separately.
- [Init]: Localhost FastAPI + Next.js single-image screening UI (with Grad-CAM + confidence/uncertainty flagging) is the Day-10 target.

### Pending Todos

None yet.

### Blockers/Concerns

- Local Python is `3.14.11`: verify PyTorch/OpenCV wheel availability in local `.venv` when setting up local test/inference environment (use Python 3.11/3.12 venv if cp314 wheels are unavailable).
- Windows PowerShell ExecutionPolicy blocks `npm.ps1`; use `npm.cmd` for frontend commands.
- Public GitHub repo (`https://github.com/SauravVenu/RetinaGuard.git`): never commit datasets, credentials, `.env` files, or model weights.

## Deferred Items

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| *(none)* | | | |

## Session Continuity

Last session: 2026-12-22
Stopped at: Phase 11 closed — E3 (`300×300`) frozen as primary experimental candidate, E1 (`224×224`) as backup, Baseline V1 preserved as permanent reference; `docs/PHASE11_FINAL_REPORT.md` finalized on `phase-11/experiment-e3`.
Resume file: `docs/PHASE11_FINAL_REPORT.md`

### Phase 11 Closure Snapshot (2026-12-22)
- **Primary Experimental Candidate:** E3 (`300×300`, Epoch 6, APTOS Val Macro-F1 `0.7304`, SHA-256 `2A4CE9DF8A5F9092F5AB77BA1082207654EB434D084A14C1CD0593727DBF1E62`)
- **Backup Candidate:** E1 (`224×224`, Epoch 11, APTOS Val Macro-F1 `0.7296`, SHA-256 `CAC69180C04740BCCEFAC3DD2735ADAA5A34D58D6943137458CB873EA1E4C5B9`)
- **Not Selected:** E2 (`224×224` + ordinal loss, APTOS Val Macro-F1 `0.7169`, artifacts retained)
- **Permanent Historical Reference (Deployed):** Baseline V1 (`224×224`, Epoch 9, APTOS Val Macro-F1 `0.6984`, SHA-256 `38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6`)
- **Diagnostic External Validation (IDRiD Clean Test, `n = 102`):** Complete (diagnostic only, not blind confirmation)
- **Pending:** Official Messidor-2 dataset access/licensing for blind independent external validation; no production model promotion performed.
