# RetinaGuard — Supabase PostgreSQL & Private Storage Integration Guide

This document describes how to connect RetinaGuard to a **Supabase** project (free tier or disposable development project) for PostgreSQL persistence, Row-Level Security (RLS), and private medical artifact storage.

> **Educational Prototype Notice:** RetinaGuard is an educational diabetic retinopathy screening prototype and is **not** a clinically validated diagnostic system. Never upload real patient data or clinical retinal images into development or test projects.

---

## 1. Required Environment Variables (Local `.env` Only — Never Commit)

Copy `.env.example` to `.env` (gitignored) and populate:

```env
RETINAGUARD_ENV=production
RETINAGUARD_REQUIRE_AUTH=true
RETINAGUARD_COOKIE_SECURE=true
RETINAGUARD_JWT_SECRET=<at-least-32-random-characters>

DATABASE_URL=postgresql+psycopg://postgres:<DB_PASSWORD>@db.<PROJECT_REF>.supabase.co:5432/postgres?sslmode=require

RETINAGUARD_STORAGE_BACKEND=supabase
SUPABASE_URL=https://<PROJECT_REF>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=<SERVER_SIDE_SERVICE_ROLE_KEY>
SUPABASE_STORAGE_BUCKET=retinaguard-private
RETINAGUARD_SIGNED_URL_TTL_SECONDS=300
```

- **Never** expose `SUPABASE_SERVICE_ROLE_KEY` in `frontend/` or any `NEXT_PUBLIC_*` variable.
- Production mode (`RETINAGUARD_ENV=production`) fails closed if `RETINAGUARD_JWT_SECRET`, `SUPABASE_URL` (HTTPS), `SUPABASE_SERVICE_ROLE_KEY`, `RETINAGUARD_REQUIRE_AUTH=true`, or `RETINAGUARD_COOKIE_SECURE=true` are missing or downgraded.

---

## 2. Database Migrations (0001 → 0004)

Run Alembic against your disposable Supabase PostgreSQL database:

```bash
python -m alembic upgrade head
```

Included migrations:
1. `0001_initial_auth` — `hospitals`, `doctors`, `revoked_tokens`
2. `0002_patients_and_screenings` — `patients`, `screening_records`
3. `0003_original_image_ref` — `screening_records.original_image_storage_ref`
4. `0004_rejected_doctor_status` — adds `'rejected'` to `doctors.ck_doctors_valid_status`

---

## 3. Apply Row-Level Security (RLS) & Create Private Storage Bucket

1. Execute `backend/migrations/supabase_rls_policies.sql` in the Supabase SQL Editor.
2. Create the private bucket `retinaguard-private` with **`public = false`** (using the SQL block at the bottom of `supabase_rls_policies.sql` or the Supabase Dashboard Storage tab).
3. Leave `storage.objects` with **no** permissive `anon` or `authenticated` policies for `retinaguard-private` so all uploads and short-lived signed URLs are mediated exclusively by FastAPI after hospital, patient, and screening ownership verification.

---

## 4. Provision the First Hospital Administrator (One-Time CLI)

```bash
python -m backend.bootstrap_admin \
  --hospital-code RG-CLINIC \
  --hospital-name "RetinaGuard Clinical Center" \
  --login-id ADMIN-001 \
  --full-name "Dr. Clinic Administrator"
```

The bootstrap command refuses to run a second time for the same hospital.

---

## 5. Running Live Supabase Verification Tests

Once `.env` is configured against a **disposable** Supabase development project:

```bash
python -m pytest tests/test_phase9_e2e_supabase.py tests/test_phase9_storage.py -v
```

- Without live credentials, the offline 15-step end-to-end test, full migration 0001→0004 upgrade/downgrade test, offline PostgreSQL DDL compilation, RLS SQL static verification, and mocked Supabase REST tests still run and pass.
- Live PostgreSQL RLS and live Supabase Storage tests are explicitly marked `SKIPPED` when credentials are absent so live integration is never falsely claimed.
