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

### Environment & Limitation
- **Docker availability on local workstation:** Docker is **not installed** on the development Windows host, so a live Linux `--memory=512m` Docker cgroup build and OOM test could not be executed locally.
- **Classification:** **Not conclusively tested** under Linux Docker 512 MB cgroup — **high OOM risk flagged** based on host RSS measurements below.

### Measured Local Host Process RSS (Windows, Python 3.14, CPU PyTorch, Baseline V1 Checkpoint, Single-Thread Caps)
Measured with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `RETINAGUARD_TORCH_NUM_THREADS=1`, `RETINAGUARD_OPENCV_NUM_THREADS=1`, synthetic fundus PNG only:

| Stage | Working Set RSS (MB) | Kernel Peak Working Set (MB) |
|---|---|---|
| Python baseline | 17.2 | 17.2 |
| After FastAPI + PyTorch + Torchvision + OpenCV imports | 379.8 | 379.8 |
| Idle after SHA-256 verification + Baseline V1 model load | 426.2 | 426.2 |
| After 1 normal `/predict?include_gradcam=false` | 455.4 | 455.4 |
| After 1 `/predict?include_gradcam=true` | 498.1 | **553.6** |
| After 5 sequential `/predict?include_gradcam=true` requests | 519.0 | **568.1** |

### Limitations & Deployment Guidance
1. **512 MB OOM Risk:** Even on a single worker with 1 CPU thread, peak process RSS reached **553.6–568.1 MB** during Grad-CAM backward passes (exceeding Render Free's 512 MB cap). Linux `python:3.11-slim` with `MALLOC_ARENA_MAX=2` may use slightly less RSS than Windows, so a real `docker run --memory=512m` test on Linux/Docker Desktop is required before relying on Render Free.
2. **If Linux Docker `--memory=512m` OOM-kills during Grad-CAM:** Either use a higher-RAM host (e.g., Render Starter 2 GB if explicitly approved, or Hugging Face Spaces Free CPU Basic with 16 GB RAM).
3. **Per-process rate limiting:** `InMemoryRateLimiter` is per-process and assumes `--workers 1` on a single instance.
