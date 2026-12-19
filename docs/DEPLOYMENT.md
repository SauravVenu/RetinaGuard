# RetinaGuard — Production Configuration & Deployment Runbook

This runbook documents the end-to-end production configuration, Supabase database/RLS setup, private model checkpoint provisioning, and backup/recovery procedures for RetinaGuard across **Vercel** (Next.js frontend), **Render** (FastAPI + Docker backend), and **Supabase** (PostgreSQL + Private Storage).

> **Educational Prototype Notice:** RetinaGuard is an educational and research diabetic retinopathy screening prototype. It is **not** a clinically validated diagnostic system and must not be used for medical diagnosis or patient care. Never upload real patient data into development or unapproved environments, and never commit `.env` files, credentials, datasets, or model weights (`*.pt`).

---

## 1. Production Architecture Overview

```text
Browser (HTTPS)
  └─ Vercel Frontend (frontend/, Next.js 14)
       └─ Same-origin rewrite: /api/backend/:path* -> ${BACKEND_INTERNAL_URL}/:path*
            └─ Render Web Service (Dockerfile, FastAPI, --workers 1, CPU-only PyTorch)
                 ├─ Supabase PostgreSQL (Session Pooler port 5432, sslmode=require, RLS forced)
                 └─ Supabase Private Storage (retinaguard-private, public=false, service-role only)
```

- **Companion guides:**
  - Production Backend Deployment Record: [docs/PRODUCTION_DEPLOYMENT_RECORD.md](PRODUCTION_DEPLOYMENT_RECORD.md)
  - Backend Docker & Render: [docs/DEPLOYMENT_RENDER_DOCKER.md](DEPLOYMENT_RENDER_DOCKER.md)
  - Vercel Frontend & Proxy: [docs/DEPLOYMENT_VERCEL_FRONTEND.md](DEPLOYMENT_VERCEL_FRONTEND.md)
  - Supabase Dev Integration: [docs/SUPABASE_INTEGRATION.md](SUPABASE_INTEGRATION.md)

---

## 2. Production vs. Development Supabase Project

The existing disposable development project (`retinaguard-dev`) has passed all live Phase 9 verification tests. Before production deployment, choose one of the two options below (**requires explicit owner approval** — do not create projects or change billing automatically):

| Aspect | Option A: Separate `retinaguard-prod` Project *(Recommended)* | Option B: Promote / Reuse `retinaguard-dev` |
|---|---|---|
| **Isolation** | Clean separation between dev testing and live users; future dev tests cannot touch prod data. | Shared credentials and database; risk of test scripts or misconfigured `.env` hitting live data. |
| **Credential Hygiene** | Fresh `DATABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `RETINAGUARD_JWT_SECRET` never used locally. | Must rotate DB password and keys before go-live. |
| **Free-Tier Cost** | **\$0** (Supabase Free Tier allows up to **2 active projects**). | **\$0** (uses 1 project). |
| **Setup Effort** | ~10 minutes (run Alembic, RLS SQL, bucket setup, checkpoint upload, `bootstrap_admin`). | ~5 minutes (already migrated; still needs bucket/checkpoint upload and `bootstrap_admin`). |

**Recommendation:** **Option A (separate `retinaguard-prod` project)** on Supabase Free Tier, keeping `retinaguard-dev` strictly for disposable automated tests.

---

## 3. Complete Environment Variable Matrix

Never commit real values, print secrets in logs, expose backend secrets via `NEXT_PUBLIC_*`, or bake `.env` into Docker images.

### A. Render Backend Service (`render.yaml` + Render Dashboard)

**Manual Secrets / Environment-Specific Variables (configure in Render Dashboard — `sync: false` in `render.yaml`):**

| Variable | Format / Requirement | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://postgres.<PROJECT_REF>:<PASSWORD>@aws-0-<REGION>.pooler.supabase.com:5432/postgres?sslmode=require` | Use Supabase **Session Pooler** (port `5432`) with `sslmode=require`. |
| `SUPABASE_URL` | `https://<PROJECT_REF>.supabase.co` | HTTPS required; production fails closed otherwise. |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase server-side `service_role` key | **Server-side only**; never expose to frontend. |
| `RETINAGUARD_JWT_SECRET` | ≥32 random characters (`python -c "import secrets; print(secrets.token_urlsafe(48))"`) | Production rejects weak/placeholder values. |
| `RETINAGUARD_CORS_ORIGINS` | `https://<your-app>.vercel.app` | Exact HTTPS origin(s); wildcard `*` is rejected. |

**Non-Secret Production Defaults (already set in `render.yaml`):**
- Security & Auth: `RETINAGUARD_ENV=production`, `RETINAGUARD_REQUIRE_AUTH=true`, `RETINAGUARD_COOKIE_SECURE=true`, `RETINAGUARD_COOKIE_SAMESITE=lax`, `RETINAGUARD_TRUST_PROXY_HEADERS=true`, `RETINAGUARD_RATE_LIMIT_ENABLED=true` (`10/60` login, `5/60` register, `20/60` predict).
- Storage & Model: `RETINAGUARD_STORAGE_BACKEND=supabase`, `SUPABASE_STORAGE_BUCKET=retinaguard-private`, `RETINAGUARD_ALLOW_DEMO_FALLBACK=false`, `RETINAGUARD_CHECKPOINT_PATH=artifacts/selected_model/final_efficientnet_b0.pt`, `RETINAGUARD_CHECKPOINT_SHA256=38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6`, `RETINAGUARD_CHECKPOINT_STORAGE_BUCKET=retinaguard-private`, `RETINAGUARD_CHECKPOINT_STORAGE_OBJECT=models/final_efficientnet_b0.pt`.
- CPU / Memory Caps: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, `RETINAGUARD_TORCH_NUM_THREADS=1`, `RETINAGUARD_OPENCV_NUM_THREADS=1`.

### B. Vercel Frontend (`frontend/`)

| Variable | Scope | Value |
|---|---|---|
| `BACKEND_INTERNAL_URL` | **Server-side only** (Vercel Dashboard) | `https://<your-render-service>.onrender.com` (never prefix with `NEXT_PUBLIC_`). |

---

## 4. Ordered Database Migration & Security Procedure

Production startup intentionally skips `Base.metadata.create_all()` and `ensure_default_hospital()`. Execute these steps in exact order against the target production Supabase database:

### Step 1 — Run Alembic Migrations (`0001` → `0004`)
With `DATABASE_URL` pointing to the production Supabase Session Pooler (port `5432`, `sslmode=require`):

```bash
python -m alembic upgrade head
python -m alembic current
```

Verified migration chain in `backend/migrations/versions/`:
1. `0001_initial_hospitals_doctors_auth.py` — `hospitals`, `doctors`, `revoked_tokens`
2. `0002_patients_and_screening_records.py` — `patients`, `screening_records`
3. `0003_add_original_image_storage_ref.py` — `screening_records.original_image_storage_ref`
4. `0004_add_rejected_doctor_status.py` — adds `'rejected'` to `doctors.ck_doctors_valid_status`

### Step 2 — Apply Row-Level Security (RLS) Policies
Execute the full contents of `backend/migrations/supabase_rls_policies.sql` in the Supabase SQL Editor (or via `psql`). This:
- Revokes all `anon` and `public` privileges on all 5 clinical tables.
- Creates `rg_current_hospital_id()`, `rg_current_doctor_id()`, `rg_current_doctor_role()`, and `rg_current_doctor_status()`.
- Enables and forces RLS (`ENABLE` + `FORCE ROW LEVEL SECURITY`) on `hospitals`, `doctors`, `revoked_tokens`, `patients`, and `screening_records`.
- Installs all 9 hospital-scoped, active-clinician policies (and deny-by-default on `revoked_tokens`).

### Step 3 — Verify Hospital Isolation (Disposable / Pre-Launch Check)
Before real users are onboarded, verify RLS enforcement using the existing transaction-rolled-back non-bypass test against a disposable/staging database:

```bash
pytest tests/test_phase9_live_rls_enforcement.py -vv
```

Confirm `authenticated` (`rolsuper=false, rolbypassrls=false`) enforces own-hospital access, denies cross-hospital `SELECT`/`INSERT`/`UPDATE`/`DELETE` (`42501`), blocks disabled/pending doctors and unset contexts, and `anon` receives permission denied — with zero residual rows.

### Step 4 — Provision the First Hospital Administrator (One-Time CLI)
Run `backend/bootstrap_admin.py` once per hospital (never exposed over HTTP; refuses replay for a hospital that already has an admin; enforces ≥12-character password hashed with Argon2id):

```bash
python -m backend.bootstrap_admin \
  --hospital-code RG-CLINIC \
  --hospital-name "RetinaGuard Clinical Center" \
  --login-id ADMIN-001 \
  --full-name "Dr. Clinic Administrator"
```

The CLI prompts securely for the administrator password (never pass passwords on the command line or commit them).

### Step 5 — Post-Bootstrap Authentication & Authorization Verification
1. Verify `GET /health` returns HTTP `200` with `trained_checkpoint_loaded: true` and `checkpoint_path: null` (redacted in production).
2. Verify `GET /health/ready` returns HTTP `200` (`{"status": "ready", "database": "connected"}`).
3. Verify unauthenticated `POST /predict` returns HTTP `401`.
4. Sign in via `/api/backend/auth/login` as `ADMIN-001`, confirm `rg_access_token` is set (`HttpOnly; Secure; SameSite=Lax; Path=/`), register a test doctor (`pending`), confirm pending login returns `403`, approve via the admin panel, and verify active login + logout revocation.

---

## 5. Private Storage & Baseline V1 Checkpoint Provisioning

### Step 1 — Create Private Bucket (`retinaguard-private`)
- Create bucket `retinaguard-private` with **`public = false`**.
- Do **not** add permissive `anon` or `authenticated` policies on `storage.objects` — all uploads and short-lived signed URLs must be mediated server-side by FastAPI using `SUPABASE_SERVICE_ROLE_KEY`.
- **Important size & MIME compatibility note for `final_efficientnet_b0.pt`:**
  - The frozen Baseline V1 checkpoint is **16,366,431 bytes (~15.61 MiB)** with MIME type `application/octet-stream`.
  - FastAPI enforces the 15 MB image upload cap and image MIME allowlist at the application layer.
  - Therefore, choose **one** of these two safe Supabase bucket configurations:
    - **Option 1 (Single private bucket):** Set `retinaguard-private` `file_size_limit = 20971520` (20 MiB) and include `application/octet-stream` alongside `image/png`, `image/jpeg`, `image/webp`, `image/bmp`, `image/tiff`, and `application/pdf`.
    - **Option 2 (Strict separation):** Keep `retinaguard-private` strictly at 15 MiB (`15728640`) with image + PDF MIME types only, create a second private bucket `retinaguard-models` (`public = false`, `file_size_limit = 20971520`, `allowed_mime_types = ['application/octet-stream']`), and set `RETINAGUARD_CHECKPOINT_STORAGE_BUCKET=retinaguard-models` on Render.

### Step 2 — Upload & Verify Baseline V1 Checkpoint
1. Confirm local SHA-256 before upload:
   ```powershell
   (Get-FileHash -Algorithm SHA256 'artifacts\selected_model\final_efficientnet_b0.pt').Hash
   # Must equal: 38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6
   ```
2. Upload `final_efficientnet_b0.pt` privately to object path `models/final_efficientnet_b0.pt` inside the configured private bucket via the Supabase Dashboard (never via a public URL).
3. Verify server-side bootstrap end-to-end (in a clean temporary directory or Render container startup):
   ```bash
   python -m backend.model_bootstrap
   ```
   Confirm structured JSON log emits `checkpoint_bootstrapped_verified` with `sha256_prefix: "38C747096AE1"`.

---

## 6. Backup, Restore & Recovery Procedures

### Supabase Free Tier Limitations (Honest Disclosure)
- **No automated daily backups or Point-in-Time Recovery (PITR)** on Supabase Free Tier.
- **Inactivity pausing:** Free-tier Supabase projects pause after **7 days** of database inactivity (resumable from the Supabase Dashboard).
- **Storage quota:** 500 MB PostgreSQL database, 1 GB private Storage.

### Database Backup Procedure (Manual / Scheduled Local `pg_dump`)
Run from a trusted operator machine with `pg_dump` (PostgreSQL 15+ client) using the Session Pooler URL (never commit `.dump` files to Git):

```bash
pg_dump --format=custom --no-owner --no-privileges \
  --dbname="postgresql://postgres.<PROJECT_REF>:<PASSWORD>@aws-0-<REGION>.pooler.supabase.com:5432/postgres?sslmode=require" \
  --file="retinaguard_backup_$(date -u +%Y%m%dT%H%M%SZ).dump"
```

Store encrypted backups outside the repository (e.g., encrypted local volume or private Google Drive).

### Database Restore Procedure
1. Provision a clean target PostgreSQL database (or empty `public` schema in a disposable recovery project).
2. Restore schema and data:
   ```bash
   pg_restore --no-owner --no-privileges --clean --if-exists \
     --dbname="<TARGET_POSTGRES_URL>" \
     retinaguard_backup_YYYYMMDDTHHMMSSZ.dump
   ```
3. Re-apply `backend/migrations/supabase_rls_policies.sql` (idempotent) to guarantee `REVOKE ALL`, `ENABLE`/`FORCE ROW LEVEL SECURITY`, and all 9 policies are intact.
4. Verify `python -m alembic current` matches `0004_rejected_doctor_status` and check `/health/ready`.

### Model Checkpoint Backup & Integrity Recovery
- Keep the permanent immutable copy of `final_efficientnet_b0.pt` in Google Drive (`MyDrive/RetinaGuard_runs/final_baseline_v1/selected_model/final_efficientnet_b0.pt`) and local gitignored `artifacts/selected_model/final_efficientnet_b0.pt`.
- Always verify SHA-256 equals `38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6` before re-uploading to Supabase Storage.

### Migration Recovery Considerations
- Always take a `pg_dump` backup before running future Alembic upgrades in production.
- Migrations `0001`–`0004` implement both `upgrade()` and `downgrade()`, and are tested offline in `tests/test_phase9_e2e_supabase.py`. If a future migration fails mid-deploy, restore from the pre-migration `pg_dump` rather than running destructive `downgrade` against live clinical data.

---

## 7. GitHub Actions CI & Post-Deployment Smoke Verification

### Automated CI Workflow (`.github/workflows/ci.yml`)
Runs automatically on every pull request targeting `main` and every push to `main` (read-only `contents: read` permissions, no secrets required, no deployment commands):
1. **`backend` (`Backend Offline Test Suite (Python 3.11)`):** Installs CPU-only PyTorch + `requirements.txt` (with `pip` caching) and runs the full offline `pytest tests/ -v` suite. Live Supabase tests skip cleanly without production secrets.
2. **`frontend` (`Frontend Typecheck & Production Build (Node 20)`):** Runs `npm ci` (with `npm` caching), `npx tsc --noEmit`, `npm run build` with a harmless dummy `BACKEND_INTERNAL_URL=https://ci-dummy-backend.invalid`, and verifies the dummy URL does not appear in `frontend/.next/static/`.

### Recommended GitHub Repository Branch Protection (Configure Manually)
In GitHub **Settings → Branches → Branch protection rules (`main`)**, require both CI status checks before merging pull requests:
- `Backend Offline Test Suite (Python 3.11)`
- `Frontend Typecheck & Production Build (Node 20)`

### Post-Deployment Smoke Test (`scripts/smoke_test_deployment.py`)
After deploying the Render backend and Vercel frontend, run the safe read-only/unauthenticated smoke test against the deployed HTTPS backend (never sends real patient data, never prints credentials):

```bash
python scripts/smoke_test_deployment.py --base-url https://<your-render-service>.onrender.com
```

Checks performed:
- `GET /health`: HTTP `200`, `status="ok"`, `trained_checkpoint_loaded=true`, `checkpoint_path=null` (redacted).
- Security headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Strict-Transport-Security` (HTTPS).
- `GET /health/ready`: HTTP `200`, `database="connected"` (distinguishes `503` DB unready from network unreachability).
- Unauthenticated `POST /predict` (tiny 4×4 synthetic PNG): rejected with HTTP `401`.
- CORS preflight with untrusted `Origin`: not reflected or wildcarded.

Exit codes: `0` (all passed), `1` (security/readiness/contract failure), `2` (backend unreachable/timeout).

### CI & Smoke-Test Limitations
- GitHub Actions runs offline tests only; live Supabase RLS and private Storage tests must be executed manually against `retinaguard-dev` when changing migrations, RLS SQL, or storage code.
- `scripts/smoke_test_deployment.py` validates public/unauthenticated perimeter security and DB readiness only; authenticated clinical flows (doctor login, approval, screening upload, PDF archive) should be verified manually with synthetic data after initial launch.
