# RetinaGuard — Docker & Render Backend Deployment Guide

This guide covers building, verifying, and deploying the RetinaGuard FastAPI inference backend (`backend/`) as a CPU-only Docker container on **Render**, backed by **Supabase** PostgreSQL and private Storage.

> **Important:** RetinaGuard is an educational and research screening prototype, not a clinically validated diagnostic system. Never commit `.env` files, credentials, datasets, or model weights (`*.pt`) to Git or bake them into Docker images.

---

## 1. Local Docker Build & Run

### Build the CPU-only image
```bash
docker build -t retinaguard-api:latest .
```

The root `Dockerfile`:
- Uses `python:3.11-slim` with minimal OS libraries (`libglib2.0-0`, `libgomp1`).
- Installs CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`) and `requirements.txt` (no CUDA packages).
- Runs as unprivileged user `retinaguard` (UID `10001`).
- Runs a single Uvicorn worker (`--workers 1`) bound to `0.0.0.0:${PORT:-8000}`.
- Excludes `.env`, `artifacts/`, `*.pt`, `frontend/`, datasets, and tests via `.dockerignore`.

### Run locally with a mounted Baseline V1 checkpoint (smoke test)
```bash
docker run --rm -p 8000:8000 --memory=512m \
  -v "$(pwd)/artifacts/selected_model/final_efficientnet_b0.pt:/app/artifacts/selected_model/final_efficientnet_b0.pt:ro" \
  -e RETINAGUARD_ENV=development \
  -e RETINAGUARD_REQUIRE_AUTH=false \
  -e RETINAGUARD_COOKIE_SECURE=false \
  -e RETINAGUARD_STORAGE_BACKEND=local \
  -e RETINAGUARD_CHECKPOINT_SHA256=38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6 \
  retinaguard-api:latest
```

---

## 2. Startup Checkpoint Bootstrap Flow

During FastAPI lifespan startup (before `RetinaGuardPredictor` is instantiated):
1. `backend/model_bootstrap.py` checks `RETINAGUARD_CHECKPOINT_PATH` (`artifacts/selected_model/final_efficientnet_b0.pt`).
2. If present locally, it verifies the exact SHA-256 against `RETINAGUARD_CHECKPOINT_SHA256`.
3. If absent (stateless Render container), it downloads `RETINAGUARD_CHECKPOINT_STORAGE_OBJECT` (`models/final_efficientnet_b0.pt`) from the private Supabase Storage bucket (`retinaguard-private`) using `SUPABASE_SERVICE_ROLE_KEY`, writes to a temporary file, verifies SHA-256 on disk, and atomically installs it with `os.replace`.
4. Any hash mismatch, corrupt download, or missing credential fails closed and aborts startup before model loading.

**Prerequisite before first Render deploy:** Upload `final_efficientnet_b0.pt` (15.6 MB) once to `models/final_efficientnet_b0.pt` in the private `retinaguard-private` Supabase bucket.

---

## 3. Manual Render Configuration (`render.yaml`)

`render.yaml` defines a single Docker web service (`retinaguard-api`) with `autoDeploy: false` and `plan: free`. Database and private Storage remain on Supabase.

Configure these **secret / environment-specific** variables manually in the Render Dashboard (declared `sync: false` in `render.yaml`):

| Variable | Description |
|---|---|
| `DATABASE_URL` | Supabase PostgreSQL Session Pooler URL (`postgresql+psycopg://...?sslmode=require`) |
| `RETINAGUARD_JWT_SECRET` | Strong random secret (≥32 chars, e.g. `secrets.token_urlsafe(48)`) |
| `RETINAGUARD_CORS_ORIGINS` | Exact Vercel frontend HTTPS origin (no wildcard `*`) |
| `SUPABASE_URL` | Supabase project HTTPS URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-side Supabase service-role key (never exposed to frontend) |

Non-secret production defaults (`RETINAGUARD_ENV=production`, `RETINAGUARD_REQUIRE_AUTH=true`, `RETINAGUARD_COOKIE_SECURE=true`, `RETINAGUARD_TRUST_PROXY_HEADERS=true`, single-thread CPU limits, and Baseline V1 SHA-256) are set in `render.yaml`.

---

## 4. Health vs. Readiness Endpoints

- **`GET /health` (Liveness — Render `healthCheckPath`):** Fast check confirming FastAPI and the loaded EfficientNet-B0 predictor are alive. Redacts `checkpoint_path` (`null`) in `production`.
- **`GET /health/ready` (Readiness):** Runs lightweight `SELECT 1` against Supabase PostgreSQL; returns HTTP `200` (`{"status": "ready", "database": "connected"}`) or HTTP `503` (`{"status": "unavailable", "database": "unavailable"}`) without exposing database credentials or error details.

---

## 5. Memory Benchmark Results & 512 MB Assessment

### Measured Linux Docker 512 MB Benchmark (`--memory=512m --memory-swap=512m`)
Executed on Docker Engine `29.10.2` (WSL 2 Linux container, cgroup v2, zero swap) with `retinaguard-api:phase10-bench` (`2.41 GB`, non-root user `retinaguard`), read-only bind-mounted Baseline V1 checkpoint (`38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6`), single-thread CPU limits, and synthetic retinal PNGs (no patient data):

| Stage | HTTP | `docker stats` Active Mem / 512 MiB (%) | cgroup v2 `memory.current` | cgroup v2 `memory.peak` |
|---|---|---|---|---|
| 1. Idle after startup + SHA-256 verify + model load | `200` | **368.7 MiB / 512 MiB (72.00%)** | 509.3 MB | 512.0 MB |
| 2. Normal `/predict?include_gradcam=false` | `200` | **397.2 MiB / 512 MiB (77.57%)** | 508.7 MB | 512.0 MB |
| 3. First `/predict?include_gradcam=true` | `200` | **468.1 MiB / 512 MiB (91.42%)** | 508.8 MB | 512.0 MB |
| 4. Five sequential `/predict?include_gradcam=true` requests | `200` (5/5) | **471.2–472.3 MiB / 512 MiB (92.0%–92.2%)** | 494.0–498.0 MB | 512.0 MB |

- **OOM-kill status:** `OOMKilled: False`, `ExitCode: 0`, flat memory plateau (zero leak across sequential Grad-CAM requests).
- **Fail-closed check (without checkpoint/Supabase credentials):** Exited cleanly with `ExitCode: 3` (`CheckpointConfigurationError`) before loading any model.
- **Classification:** **512 MB compatible (tight headroom — 92.2% peak utilization / ~39.7 MiB remaining).**

### Limitations & Deployment Guidance
1. **Tight 512 MB Headroom (~40 MiB):** Render Free is viable for low-concurrency prototype/demo testing (`--workers 1`, sequential requests, standard fundus PNG/JPEG sizes). High-resolution 10–15 MB uploads, concurrent traffic, or buffering the 15.6 MB cold-start checkpoint download could approach the 512 MiB cap; a 1–2 GB plan is advisable if scaling beyond a demo.
2. **Per-process rate limiting:** `InMemoryRateLimiter` is per-process and assumes `--workers 1` on a single instance.
3. **Full production setup:** See [docs/DEPLOYMENT.md](DEPLOYMENT.md) for Supabase migrations, RLS, private bucket sizing for the 15.61 MiB checkpoint, `bootstrap_admin.py`, and backup/restore procedures.
