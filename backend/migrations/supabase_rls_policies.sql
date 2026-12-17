-- =============================================================================
-- RetinaGuard — Phase 9 Step E: Supabase PostgreSQL Row-Level Security (RLS)
-- =============================================================================
-- Apply AFTER running `alembic upgrade head` (migrations 0001 through 0004).
--
-- IMPORTANT SECURITY ARCHITECTURE NOTE:
-- - Supabase `service_role` bypasses RLS by design. FastAPI independently
--   enforces JWT authentication, active doctor status, hospital_id scoping,
--   RBAC (`require_hospital_admin`), CSRF protection, and exact artifact
--   ownership (`validate_screening_artifact_path`) on every request.
-- - These RLS policies provide defense-in-depth at the PostgreSQL layer so
--   anonymous (`anon`) and non-service-role clients cannot read or modify any
--   clinical records across hospitals or bypass active-status checks.
-- =============================================================================

BEGIN;

-- 1. Revoke all default public/anon access on clinical tables
REVOKE ALL ON TABLE public.hospitals FROM anon, public;
REVOKE ALL ON TABLE public.doctors FROM anon, public;
REVOKE ALL ON TABLE public.revoked_tokens FROM anon, public;
REVOKE ALL ON TABLE public.patients FROM anon, public;
REVOKE ALL ON TABLE public.screening_records FROM anon, public;

-- 2. Session-context helpers (safe NULL return when unset)
CREATE OR REPLACE FUNCTION public.rg_current_hospital_id()
RETURNS text
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_hospital_id', true), '');
$$;

CREATE OR REPLACE FUNCTION public.rg_current_doctor_id()
RETURNS text
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_doctor_id', true), '');
$$;

CREATE OR REPLACE FUNCTION public.rg_current_doctor_role()
RETURNS text
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_doctor_role', true), '');
$$;

CREATE OR REPLACE FUNCTION public.rg_current_doctor_status()
RETURNS text
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_doctor_status', true), '');
$$;

-- 3. Enable & force RLS on every clinical table
ALTER TABLE public.hospitals ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.hospitals FORCE ROW LEVEL SECURITY;

ALTER TABLE public.doctors ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.doctors FORCE ROW LEVEL SECURITY;

ALTER TABLE public.revoked_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.revoked_tokens FORCE ROW LEVEL SECURITY;

ALTER TABLE public.patients ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.patients FORCE ROW LEVEL SECURITY;

ALTER TABLE public.screening_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.screening_records FORCE ROW LEVEL SECURITY;

-- 4. Hospitals policies (active clinicians may only read their own hospital)
DROP POLICY IF EXISTS rg_hospitals_select_own ON public.hospitals;
CREATE POLICY rg_hospitals_select_own
    ON public.hospitals
    FOR SELECT
    USING (
        public.rg_current_doctor_status() = 'active'
        AND id = public.rg_current_hospital_id()
    );

-- 5. Doctors policies
--    - Active doctor may read their own record
--    - Active hospital_admin may read/update doctors strictly within their own hospital
DROP POLICY IF EXISTS rg_doctors_select_scoped ON public.doctors;
CREATE POLICY rg_doctors_select_scoped
    ON public.doctors
    FOR SELECT
    USING (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
        AND (
            id = public.rg_current_doctor_id()
            OR public.rg_current_doctor_role() = 'hospital_admin'
        )
    );

DROP POLICY IF EXISTS rg_doctors_admin_update_own_hospital ON public.doctors;
CREATE POLICY rg_doctors_admin_update_own_hospital
    ON public.doctors
    FOR UPDATE
    USING (
        public.rg_current_doctor_status() = 'active'
        AND public.rg_current_doctor_role() = 'hospital_admin'
        AND hospital_id = public.rg_current_hospital_id()
    )
    WITH CHECK (
        hospital_id = public.rg_current_hospital_id()
    );

-- 6. Patients policies (strict hospital isolation, active clinicians only)
DROP POLICY IF EXISTS rg_patients_hospital_select ON public.patients;
CREATE POLICY rg_patients_hospital_select
    ON public.patients
    FOR SELECT
    USING (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    );

DROP POLICY IF EXISTS rg_patients_hospital_insert ON public.patients;
CREATE POLICY rg_patients_hospital_insert
    ON public.patients
    FOR INSERT
    WITH CHECK (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    );

DROP POLICY IF EXISTS rg_patients_hospital_update ON public.patients;
CREATE POLICY rg_patients_hospital_update
    ON public.patients
    FOR UPDATE
    USING (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    )
    WITH CHECK (
        hospital_id = public.rg_current_hospital_id()
    );

-- 7. Screening records policies (strict hospital isolation, active clinicians only)
DROP POLICY IF EXISTS rg_screenings_hospital_select ON public.screening_records;
CREATE POLICY rg_screenings_hospital_select
    ON public.screening_records
    FOR SELECT
    USING (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    );

DROP POLICY IF EXISTS rg_screenings_hospital_insert ON public.screening_records;
CREATE POLICY rg_screenings_hospital_insert
    ON public.screening_records
    FOR INSERT
    WITH CHECK (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    );

DROP POLICY IF EXISTS rg_screenings_hospital_update ON public.screening_records;
CREATE POLICY rg_screenings_hospital_update
    ON public.screening_records
    FOR UPDATE
    USING (
        public.rg_current_doctor_status() = 'active'
        AND hospital_id = public.rg_current_hospital_id()
    )
    WITH CHECK (
        hospital_id = public.rg_current_hospital_id()
    );

-- 8. Revoked tokens: deny all non-owner/non-service access (no permissive policies created)

-- 9. Supabase Private Storage bucket provisioning (idempotent, strictly private)
--    Run inside Supabase SQL Editor where the `storage` schema exists:
--
--    INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
--    VALUES (
--        'retinaguard-private',
--        'retinaguard-private',
--        false,
--        15728640,
--        ARRAY[
--            'image/png',
--            'image/jpeg',
--            'image/webp',
--            'image/bmp',
--            'image/tiff',
--            'application/pdf'
--        ]
--    )
--    ON CONFLICT (id) DO UPDATE SET public = false;
--
--    NOTE: Do NOT add permissive `anon` or `authenticated` SELECT/INSERT/UPDATE/DELETE
--    policies on `storage.objects` for `bucket_id = 'retinaguard-private'`. All uploads
--    and short-lived signed URL generation MUST flow through the FastAPI backend using
--    server-side service-role credentials after hospital/patient/screening authorization.

COMMIT;
