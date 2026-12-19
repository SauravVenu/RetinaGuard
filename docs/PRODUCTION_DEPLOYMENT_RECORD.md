# RetinaGuard — Production Backend Deployment Record

**Deployment Date:** 2026-12-19  
**Component Deployed:** FastAPI Inference Backend (`backend/` via root `Dockerfile`)  
**Hosting Platform:** Render Free Web Service (Docker, CPU-only, `--workers 1`)  
**Production Backend URL:** `https://retinaguard-api-va5c.onrender.com`  
**Source Baseline:** `main` (`a766d8d` — PR #6 merging Phase 10 production deployment preparation)

> **Medical & Clinical Safety Disclaimer:** RetinaGuard is strictly an **educational and research screening prototype**. It is **not** a clinically validated diagnostic system and must **not** be used for medical diagnosis, treatment decisions, or patient care.

---

## 1. Deployment Scope & Current Status

| Component | Production Status | Notes |
|---|---|---|
| **Supabase Production Database (`retinaguard-prod`)** | **Verified & Connected** | Alembic migrations `0001`–`0004` applied (`0004_rejected_doctor_status (head)`). RLS enabled and forced on all 5 clinical tables (`hospitals`, `doctors`, `revoked_tokens`, `patients`, `screening_records`) with 9 verified policies. |
| **Supabase Private Storage (`retinaguard-models`, `retinaguard-private`)** | **Verified** | Both buckets private (`public = false`) with zero permissive `anon`/`authenticated` `storage.objects` policies. Baseline V1 checkpoint uploaded to `retinaguard-models/models/final_efficientnet_b0.pt`. |
| **FastAPI Backend (Render Free)** | **Deployed & Verified** | Live at `https://retinaguard-api-va5c.onrender.com`. Verified `/health` and `/health/ready` on 2026-12-19. |
| **Next.js Frontend (Vercel)** | **Not Yet Deployed** | Same-origin `/api/backend` proxy prepared in Phase 10; live Vercel deployment and end-to-end production browser verification remain pending. |

---

## 2. Verified Live Backend Checks (2026-12-19)

### A. Liveness & Model Loading (`GET /health`)
Confirmed live response from `https://retinaguard-api-va5c.onrender.com/health`:
- `status`: `"ok"`
- `model_architecture`: `"efficientnet_b0"`
- `trained_checkpoint_loaded`: `true`
- `device`: `"cpu"`
- Production path redaction active (internal filesystem `checkpoint_path` is not exposed).

### B. Database Readiness (`GET /health/ready`)
Confirmed live response from `https://retinaguard-api-va5c.onrender.com/health/ready`:
- `status`: `"ready"`
- `database`: `"connected"` (lightweight `SELECT 1` succeeded against `retinaguard-prod` PostgreSQL via Supabase Session Pooler).

### C. Baseline V1 Checkpoint Bootstrap Integrity
- **Artifact:** `models/final_efficientnet_b0.pt` in private bucket `retinaguard-models`
- **Verified Size:** `16,366,431` bytes (~15.61 MiB)
- **Verified SHA-256:** `38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6`
- Retrieved server-side at container startup via `backend/model_bootstrap.py` and SHA-256 verified before `RetinaGuardPredictor` initialized. No model weights or secrets are baked into the Docker image or Git history.

---

## 3. Known Free-Tier Limitations & Operational Notes

1. **Render Free 512 MB RAM ceiling:** Local Linux Docker cgroup v2 benchmarking measured `472.3 MiB / 512 MiB` peak active memory during Grad-CAM (~40 MiB headroom). Suitable for low-concurrency prototype/demo testing (`--workers 1`, single-thread CPU caps); high-resolution uploads or concurrent requests may risk OOM under 512 MB.
2. **Cold starts & sleep:** Render Free sleeps after 15 minutes of inactivity; the first request after sleep incurs a ~20–45 second cold start while the container verifies/loads EfficientNet-B0.
3. **Per-process rate limiting:** `InMemoryRateLimiter` runs per worker process and is not distributed across multiple instances.
4. **Supabase Free database limits:** Pauses after 7 days of inactivity and does not include automated daily backups or PITR (use manual `pg_dump` per [docs/DEPLOYMENT.md](DEPLOYMENT.md)).
5. **Frontend & end-to-end integration pending:** Production `RETINAGUARD_CORS_ORIGINS` on Render must be updated to the final Vercel HTTPS origin once the Next.js frontend is deployed, followed by full end-to-end authentication, screening, and PDF archival verification.
