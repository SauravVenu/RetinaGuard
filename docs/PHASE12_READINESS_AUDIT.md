# RetinaGuard — Phase 12 Readiness Audit

**Audit Date:** 2026-12-22  
**Audit Branch:** `phase-12/final-application-release`  
**Starting `origin/main` SHA:** `6497906c9d46c15699d17259d1cdfadbd3a53812`  
**Audit Mode:** Strictly READ-ONLY (no application code, migrations, checkpoints, datasets, or production services modified).

---

## 1. Current Git & Deployment Configuration Findings (Verified Facts)

- **`origin/main` Head:** `6497906c9d46c15699d17259d1cdfadbd3a53812` (`Merge pull request #16 from SauravVenu/phase-11/experiment-e3`).
  - Confirmed merged in `main`: Phase 10 production deployment (`PR #6`), Doctor ID auth (`PR #10`), hospital-wide patient history (`PR #11`), Render 512 MiB memory stability hotfix (`PR #13`, `d5fb8a4`), and Phase 11 ML experiments E1 (`PR #14`), E2 (`PR #15`), and E3 + Final Report (`PR #16`).
- **CRITICAL FINDING — PR #12 (`fix/doctor-history-and-pdf-reviewer`) IS NOT MERGED INTO `main`:**
  - `origin/fix/doctor-history-and-pdf-reviewer` contains **7 unmerged commits** ahead of `origin/main`:
    - `3756a69` — `GET /screenings/mine` (doctor-scoped own screening history)
    - `5d810a6` — load doctor's own screenings on login + dynamic PDF reviewer name
    - `44c3c5f` — regression tests for `/screenings/mine` and dynamic PDF reviewer
    - `fa59831` — distinguish transient DB/cold-start `5xx` errors from `401` invalid credentials
    - `8f38f67` — migration `0006_add_reviewed_by_doctor_id` and persist reviewing doctor identity
    - `c83b497` — use persisted reviewer in PDF/preview + 0006 regression tests
    - `c51d2fd` — clear selected patient ref before refreshing own history
  - **Impact:** On `main`, database migrations stop at `0005_unique_doctor_id.py` (no `0006_add_reviewed_by_doctor_id.py`), `GET /screenings/mine` is absent, persistent PDF reviewer identity is absent, and transient DB/cold-start `503` vs `401` login classification is absent.
- **Unverified (Production-Only — Not Accessed):** Live Render (`retinaguard-api-va5c.onrender.com`), live Vercel (`retina-guard-rho.vercel.app`), and live Supabase (`retinaguard-prod`) runtime state, environment variables, and applied migration head were not probed during this read-only repo audit.

---

## 2. Completed Work That Must Not Be Repeated

| Workstream | Status on `main` (`6497906`) | Evidence |
|---|---|---|
| Phase 8 frontend redesign & patient-context preservation | **Merged & Verified** | Present in `frontend/` and `test_phase7_8_backend_integration.py` |
| Multi-hospital Doctor ID authentication (login + pending approval) | **Merged & Verified** | `PR #10` (`0005_unique_doctor_id.py`, `test_phase11_doctor_id_auth.py`, `test_phase9_approval_workflow.py`) |
| Hospital-wide patient history with explicit Hospital ID lookup | **Merged & Verified** | `PR #11` (`test_hospital_wide_patient_history.py`) |
| Forced PostgreSQL RLS & private Supabase Storage + signed URLs | **Merged & Verified** | `test_phase9_storage.py`, `test_phase9_e2e_supabase.py`, `test_phase9_live_rls_enforcement.py` |
| Render 512 MiB memory stability hotfix (lazy matplotlib + `malloc_trim`) | **Merged & Verified** | `PR #13` (`d5fb8a4`, `test_inference_predictor.py`) |
| Phase 11 ML experiments (E1, E2, E3), IDRiD diagnostic validation & freeze | **Merged & Verified** | `PR #14`, `PR #15`, `PR #16` (`docs/PHASE11_FINAL_REPORT.md`) |
| Doctor own-history (`/screenings/mine`), migration `0006` reviewer identity, `503` vs `401` login fix | **Implemented & Tested on PR #12, NOT YET MERGED** | `origin/fix/doctor-history-and-pdf-reviewer` (`c51d2fd`) |

---

## 3. Existing Test Coverage & CI Evidence (Verified Facts)

- **CI Workflow (`.github/workflows/ci.yml`):** Runs on every push/PR to `main` with two jobs:
  1. `backend` (Python 3.11, CPU PyTorch): `python -m pytest tests/ -v` across all 27 test files (`138 passed, 3 skipped` offline on `PR #16`, where the 3 skipped tests are live Supabase tests gated by env vars).
  2. `frontend` (Node 20): `npm ci`, `npx tsc --noEmit`, `npm run build` (with dummy `BACKEND_INTERNAL_URL`), and a bundle-leak check confirming `BACKEND_INTERNAL_URL` is absent from `.next/static/`.
- **Note on `frontend/package.json`:** Uses `npx tsc --noEmit` (there is no `npm run typecheck` script).

---

## 4. Missing Tests & Remaining Application Risks

1. **Unmerged PR #12 gap (High):** Until PR #12 is merged (and migration `0006_add_reviewed_by_doctor_id` is applied to `retinaguard-prod`), production lacks doctor-specific own-history loading, persisted PDF reviewer identity, and `503` vs `401` cold-start login classification.
2. **No automated browser E2E suite in CI:** Frontend CI checks TypeScript and Next.js build, but does not run automated Playwright/Cypress browser tests covering login → upload → Grad-CAM → review → PDF download → logout.
3. **No live post-deploy smoke run recorded on `6497906`:** Needs a single clean manual/scripted end-to-end verification against the live Vercel + Render + Supabase stack after final merges.

---

## 5. Security & Hospital-Isolation Readiness

- **Verified in `main`:**
  - Every patient/screening endpoint requires an active authenticated doctor (`require_active_doctor`); hospital and doctor IDs derive exclusively from the signed JWT / DB session.
  - Explicit `GET /patients/lookup` and `GET /screenings?patient_id=...` enforce hospital isolation; cross-hospital access returns 404/403 (covered by `test_hospital_wide_patient_history.py`, `test_phase9_patients_screenings.py`).
  - `ConfigDict(extra="forbid")` on request schemas, Argon2id password hashing, CSRF protection, rate limiting, JWT revocation, security headers, and forced Supabase RLS policies (`test_phase9_auth.py`, `test_phase10_backend_hardening.py`).
  - Production storage fails closed without Supabase (`test_phase9_storage.py`).
- **Remaining security check:** Confirm `0006_add_reviewed_by_doctor_id` (when PR #12 is merged) preserves all 9 forced RLS policies cleanly on PostgreSQL before applying to production.

---

## 6. ML Model Integration & Render 512 MiB Compatibility Risks

- **Current Production Model (Verified):** `backend/model_bootstrap.py` defaults to `artifacts/selected_model/final_efficientnet_b0.pt` with hard-coded `BASELINE_V1_CHECKPOINT_SHA256 = 38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6`. Baseline V1 remains the deployed production model.
- **E1 (`224×224`) Compatibility:** Drop-in compatible with `ml/inference/predictor.py` and Render's 512 MiB memory budget (same architecture, resolution, and preprocessing as Baseline V1).
- **E3 (`300×300`) Compatibility & Risks:**
  - `ml/inference/predictor.py` reads `model_config` and `preprocessing_config` from the checkpoint, so `300×300` is architecturally compatible, **but**:
    1. **Render 512 MiB RAM risk:** `300×300` inference + Grad-CAM has **not** yet been benchmarked in the strict 512 MiB Linux Docker container (Baseline V1 peaked at `491.5 MiB` on a 6.72 MP image — only `~20 MiB` headroom).
    2. **Latency & calibration:** `300×300` increases CPU inference latency (~`1.7×–1.8×`), and E3's APTOS validation ECE (`0.0720`, under-confident) may trigger more `< 0.60` low-confidence flags.
- **Required Before Any Future Model Promotion:** Strict 512 MiB Docker memory benchmark on 6.72 MP + Grad-CAM, upload of verified checkpoint to `retinaguard-models`, and explicit owner approval. **No model promotion is performed in this audit.**

---

## 7. Prioritized Phase 12 Execution Plan

1. **P0 — Decide & Integrate PR #12 (`fix/doctor-history-and-pdf-reviewer`):** Review/merge PR #12 into `main` (and apply migration `0006` to `retinaguard-prod` with owner approval) so doctor own-history, persistent PDF reviewer identity, and `503` vs `401` login handling are live.
2. **P1 — Full Offline Verification Gate:** Run full backend `pytest tests/ -v`, frontend `npx tsc --noEmit`, and `npm run build` on the integrated release candidate.
3. **P2 — Live End-to-End Application UAT:** Verify full doctor workflow on live Vercel + Render + Supabase using synthetic test accounts (login, cold-start behavior, patient lookup, fundus upload, prediction + Grad-CAM, review persistence, PDF download, cross-hospital isolation, logout).
4. **P3 — Release Tag & Final Release Notes:** Tag the verified release on `main` (retaining Baseline V1 in production unless a separate E3/E1 promotion benchmark is later approved).

---

## 8. Readiness Decision

**DECISION: GO (with PR #12 integration as Step 1)** — The repository, CI pipeline, security controls, and Render memory hotfix are healthy and ready for Phase 12 application testing. Merging PR #12 (and applying migration `0006` if approved) should happen first so Phase 12 UAT tests the complete, intended feature set.
