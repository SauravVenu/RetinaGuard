"""Phase 9: Live PostgreSQL Row-Level Security (RLS) enforcement verification.

Executes genuine non-superuser, NOBYPASSRLS enforcement assertions against a
disposable Supabase/PostgreSQL database using synthetic Hospital A and
Hospital B records inside an unconditionally rolled-back outer transaction.

Skipped automatically when ``RETINAGUARD_TEST_POSTGRES_URL`` is not configured.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from typing import Callable, Iterator
import uuid

import pytest
from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError

from backend.db import create_db_engine

CLINICAL_TABLES = (
    "hospitals",
    "doctors",
    "revoked_tokens",
    "patients",
    "screening_records",
)


def _has_live_disposable_postgres() -> bool:
    url = os.environ.get("RETINAGUARD_TEST_POSTGRES_URL", "").strip()
    return url.startswith("postgresql")


def _extract_pg_sqlstate(exc: DBAPIError) -> str | None:
    orig = getattr(exc, "orig", None)
    if orig is None:
        return None
    # psycopg v3 exposes .sqlstate; pg8000 stores a dict {'C': '42501', ...} in args[0]
    sqlstate = getattr(orig, "sqlstate", None)
    if sqlstate:
        return str(sqlstate)
    args = getattr(orig, "args", ())
    if args and isinstance(args[0], dict) and "C" in args[0]:
        return str(args[0]["C"])
    return None


def _assert_denied_42501(conn: Connection, action: Callable[[], None], label: str) -> None:
    """Execute ``action`` inside a SAVEPOINT and assert PostgreSQL denies it with SQLSTATE 42501."""
    sp = conn.begin_nested()
    try:
        action()
    except DBAPIError as exc:
        sp.rollback()
        sqlstate = _extract_pg_sqlstate(exc)
        msg = str(exc).lower()
        assert sqlstate == "42501" or "row-level security" in msg or "permission denied" in msg, (
            f"{label}: expected SQLSTATE 42501 / RLS or permission denial, got sqlstate={sqlstate!r}: {exc}"
        )
        return
    sp.rollback()
    pytest.fail(f"{label}: expected PostgreSQL 42501 denial, but statement succeeded")


@contextmanager
def _rls_context(
    conn: Connection,
    *,
    role: str = "authenticated",
    hospital_id: str | None = None,
    doctor_id: str | None = None,
    doctor_role: str | None = None,
    doctor_status: str | None = None,
) -> Iterator[None]:
    """Run an isolated scenario inside a SAVEPOINT with transaction-local role and GUCs."""
    sp = conn.begin_nested()
    try:
        if role not in ("authenticated", "anon"):
            raise ValueError(f"Unsupported test role: {role}")
        conn.execute(text(f"SET LOCAL ROLE {role}"))
        # Set or clear each GUC transaction-locally (is_local = true)
        gucs = {
            "app.current_hospital_id": hospital_id or "",
            "app.current_doctor_id": doctor_id or "",
            "app.current_doctor_role": doctor_role or "",
            "app.current_doctor_status": doctor_status or "",
        }
        for key, value in gucs.items():
            conn.execute(
                text("SELECT set_config(:k, :v, true)"),
                {"k": key, "v": value},
            )
        yield
    finally:
        # Always roll back the scenario savepoint so SET LOCAL ROLE, GUCs, and mutations reset cleanly.
        if sp.is_active:
            sp.rollback()


@pytest.mark.skipif(
    not _has_live_disposable_postgres(),
    reason="Live disposable PostgreSQL RETINAGUARD_TEST_POSTGRES_URL is not configured.",
)
def test_live_postgres_rls_cross_hospital_and_role_enforcement() -> None:
    """Verify genuine PostgreSQL RLS enforcement under non-superuser NOBYPASSRLS role."""
    pg_url = os.environ["RETINAGUARD_TEST_POSTGRES_URL"]
    engine = create_db_engine(pg_url)

    now = datetime.now(timezone.utc)
    hosp_a = str(uuid.uuid4())
    hosp_b = str(uuid.uuid4())
    doc_a_active = str(uuid.uuid4())
    admin_a_active = str(uuid.uuid4())
    doc_a_disabled = str(uuid.uuid4())
    doc_a_pending = str(uuid.uuid4())
    doc_b_active = str(uuid.uuid4())
    patient_a = str(uuid.uuid4())
    patient_b = str(uuid.uuid4())
    screening_a = str(uuid.uuid4())
    screening_b = str(uuid.uuid4())
    jti_a = f"rls-jti-{uuid.uuid4().hex[:16]}"
    probs_json = json.dumps(
        [
            {"grade": 0, "label": "No DR", "probability": 0.9},
            {"grade": 1, "label": "Mild", "probability": 0.05},
            {"grade": 2, "label": "Moderate", "probability": 0.03},
            {"grade": 3, "label": "Severe", "probability": 0.01},
            {"grade": 4, "label": "Proliferative DR", "probability": 0.01},
        ]
    )

    try:
        # Baseline pre-check on a separate connection before opening the test transaction
        with engine.connect() as pre_conn:
            baseline_grants = set(
                pre_conn.execute(
                    text(
                        "SELECT grantee, table_name, privilege_type "
                        "FROM information_schema.role_table_grants "
                        "WHERE table_schema = 'public' AND grantee IN ('authenticated', 'anon') "
                        "AND table_name IN ('hospitals','doctors','revoked_tokens','patients','screening_records')"
                    )
                ).fetchall()
            )

        with engine.connect() as conn:
            outer_tx = conn.begin()
            try:
                # 1. Verify authenticated and anon roles genuinely cannot bypass RLS
                role_rows = dict(
                    (r[0], (bool(r[1]), bool(r[2])))
                    for r in conn.execute(
                        text(
                            "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles "
                            "WHERE rolname IN ('authenticated', 'anon')"
                        )
                    ).fetchall()
                )
                assert role_rows["authenticated"] == (False, False), (
                    f"authenticated must have rolsuper=false, rolbypassrls=false; got {role_rows['authenticated']}"
                )
                assert role_rows["anon"] == (False, False), (
                    f"anon must have rolsuper=false, rolbypassrls=false; got {role_rows['anon']}"
                )

                # Verify ENABLE + FORCE RLS is active on all 5 tables
                rls_rows = conn.execute(
                    text(
                        "SELECT relname, relrowsecurity, relforcerowsecurity "
                        "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = 'public' "
                        "AND relname IN ('hospitals','doctors','revoked_tokens','patients','screening_records')"
                    )
                ).fetchall()
                assert len(rls_rows) == 5
                for tbl, enabled, forced in rls_rows:
                    assert enabled is True and forced is True, (
                        f"Expected ENABLE+FORCE RLS on public.{tbl}, got enabled={enabled}, forced={forced}"
                    )

                # 2. Seed synthetic Hospital A & Hospital B records inside uncommitted outer transaction
                conn.execute(
                    text(
                        "INSERT INTO public.hospitals (id, code, name, created_at) "
                        "VALUES (:id, :code, :name, :ts)"
                    ),
                    [
                        {"id": hosp_a, "code": f"RLS-A-{hosp_a[:8]}", "name": "Synthetic Hospital A", "ts": now},
                        {"id": hosp_b, "code": f"RLS-B-{hosp_b[:8]}", "name": "Synthetic Hospital B", "ts": now},
                    ],
                )
                conn.execute(
                    text(
                        "INSERT INTO public.doctors "
                        "(id, hospital_id, hospital_login_id, full_name, email, password_hash, role, status, created_at) "
                        "VALUES (:id, :hid, :lid, :name, :email, :ph, :role, :status, :ts)"
                    ),
                    [
                        {
                            "id": doc_a_active,
                            "hid": hosp_a,
                            "lid": "SYN-DOC-A",
                            "name": "Synthetic Active Doctor A",
                            "email": "doca@example.invalid",
                            "ph": "synthetic-hash-placeholder",
                            "role": "doctor",
                            "status": "active",
                            "ts": now,
                        },
                        {
                            "id": admin_a_active,
                            "hid": hosp_a,
                            "lid": "SYN-ADMIN-A",
                            "name": "Synthetic Admin A",
                            "email": "admina@example.invalid",
                            "ph": "synthetic-hash-placeholder",
                            "role": "hospital_admin",
                            "status": "active",
                            "ts": now,
                        },
                        {
                            "id": doc_a_disabled,
                            "hid": hosp_a,
                            "lid": "SYN-DIS-A",
                            "name": "Synthetic Disabled Doctor A",
                            "email": "disa@example.invalid",
                            "ph": "synthetic-hash-placeholder",
                            "role": "doctor",
                            "status": "disabled",
                            "ts": now,
                        },
                        {
                            "id": doc_a_pending,
                            "hid": hosp_a,
                            "lid": "SYN-PEND-A",
                            "name": "Synthetic Pending Doctor A",
                            "email": "penda@example.invalid",
                            "ph": "synthetic-hash-placeholder",
                            "role": "doctor",
                            "status": "pending",
                            "ts": now,
                        },
                        {
                            "id": doc_b_active,
                            "hid": hosp_b,
                            "lid": "SYN-DOC-B",
                            "name": "Synthetic Active Doctor B",
                            "email": "docb@example.invalid",
                            "ph": "synthetic-hash-placeholder",
                            "role": "doctor",
                            "status": "active",
                            "ts": now,
                        },
                    ],
                )
                conn.execute(
                    text(
                        "INSERT INTO public.patients "
                        "(id, hospital_id, created_by_doctor_id, hospital_patient_id, full_name, age, sex, created_at, updated_at) "
                        "VALUES (:id, :hid, :did, :hpid, :name, :age, :sex, :ts, :ts)"
                    ),
                    [
                        {
                            "id": patient_a,
                            "hid": hosp_a,
                            "did": doc_a_active,
                            "hpid": f"SYN-PT-A-{patient_a[:8]}",
                            "name": "Synthetic Patient A",
                            "age": 54,
                            "sex": "Female",
                            "ts": now,
                        },
                        {
                            "id": patient_b,
                            "hid": hosp_b,
                            "did": doc_b_active,
                            "hpid": f"SYN-PT-B-{patient_b[:8]}",
                            "name": "Synthetic Patient B",
                            "age": 61,
                            "sex": "Male",
                            "ts": now,
                        },
                    ],
                )
                conn.execute(
                    text(
                        "INSERT INTO public.screening_records "
                        "(id, reference_id, hospital_id, patient_id, doctor_id, eye, screened_at, "
                        " predicted_grade, predicted_label, confidence, probabilities_json, "
                        " model_architecture, status, is_uncertain, quality_passed, "
                        " doctor_note, clinician_reviewed, created_at, updated_at) "
                        "VALUES (:id, :ref, :hid, :pid, :did, 'Right Eye (OD)', :ts, "
                        " 0, 'No DR', 0.9, CAST(:probs AS json), "
                        " 'efficientnet_b0', 'completed', false, true, "
                        " 'Synthetic note', false, :ts, :ts)"
                    ),
                    [
                        {
                            "id": screening_a,
                            "ref": f"SYN-SCR-A-{screening_a[:8]}",
                            "hid": hosp_a,
                            "pid": patient_a,
                            "did": doc_a_active,
                            "ts": now,
                            "probs": probs_json,
                        },
                        {
                            "id": screening_b,
                            "ref": f"SYN-SCR-B-{screening_b[:8]}",
                            "hid": hosp_b,
                            "pid": patient_b,
                            "did": doc_b_active,
                            "ts": now,
                            "probs": probs_json,
                        },
                    ],
                )
                conn.execute(
                    text(
                        "INSERT INTO public.revoked_tokens (jti, doctor_id, expires_at, revoked_at) "
                        "VALUES (:jti, :did, :exp, :ts)"
                    ),
                    {
                        "jti": jti_a,
                        "did": doc_a_active,
                        "exp": now + timedelta(hours=1),
                        "ts": now,
                    },
                )

                # Temporary transaction-scoped DML grants for `authenticated` so RLS policies
                # (not table-level GRANTs) are what enforce row isolation; reverted on outer ROLLBACK.
                conn.execute(
                    text(
                        "GRANT SELECT, INSERT, UPDATE, DELETE ON "
                        "public.hospitals, public.doctors, public.revoked_tokens, "
                        "public.patients, public.screening_records TO authenticated"
                    )
                )

                # -----------------------------------------------------------------
                # Scenario A: Active Doctor A — own hospital allowed, Hospital B denied
                # -----------------------------------------------------------------
                with _rls_context(
                    conn,
                    role="authenticated",
                    hospital_id=hosp_a,
                    doctor_id=doc_a_active,
                    doctor_role="doctor",
                    doctor_status="active",
                ):
                    assert conn.execute(text("SELECT current_user")).scalar() == "authenticated"

                    # Permitted SELECTs
                    visible_hospitals = {
                        r[0] for r in conn.execute(text("SELECT id FROM public.hospitals")).fetchall()
                    }
                    assert visible_hospitals == {hosp_a}

                    visible_doctors = {
                        r[0] for r in conn.execute(text("SELECT id FROM public.doctors")).fetchall()
                    }
                    assert visible_doctors == {doc_a_active}

                    visible_patients = {
                        r[0] for r in conn.execute(text("SELECT id FROM public.patients")).fetchall()
                    }
                    assert visible_patients == {patient_a}

                    visible_screenings = {
                        r[0] for r in conn.execute(text("SELECT id FROM public.screening_records")).fetchall()
                    }
                    assert visible_screenings == {screening_a}

                    # revoked_tokens is deny-by-default
                    assert conn.execute(text("SELECT count(*) FROM public.revoked_tokens")).scalar() == 0

                    # Permitted INSERT & UPDATE within Hospital A
                    new_pt_a = str(uuid.uuid4())
                    conn.execute(
                        text(
                            "INSERT INTO public.patients "
                            "(id, hospital_id, created_by_doctor_id, hospital_patient_id, full_name, age, sex, created_at, updated_at) "
                            "VALUES (:id, :hid, :did, :hpid, 'Synthetic Patient A2', 45, 'Other', :ts, :ts)"
                        ),
                        {
                            "id": new_pt_a,
                            "hid": hosp_a,
                            "did": doc_a_active,
                            "hpid": f"SYN-PT-A2-{new_pt_a[:8]}",
                            "ts": now,
                        },
                    )
                    upd_own_pt = conn.execute(
                        text("UPDATE public.patients SET full_name = 'Updated Patient A' WHERE id = :id"),
                        {"id": patient_a},
                    )
                    assert upd_own_pt.rowcount == 1

                    upd_own_scr = conn.execute(
                        text("UPDATE public.screening_records SET doctor_note = 'Updated note A' WHERE id = :id"),
                        {"id": screening_a},
                    )
                    assert upd_own_scr.rowcount == 1

                    # Denied cross-hospital UPDATEs (0 rows visible -> 0 rows updated)
                    upd_other_pt = conn.execute(
                        text("UPDATE public.patients SET full_name = 'Tampered B' WHERE id = :id"),
                        {"id": patient_b},
                    )
                    assert upd_other_pt.rowcount == 0

                    upd_other_scr = conn.execute(
                        text("UPDATE public.screening_records SET doctor_note = 'Tampered B' WHERE id = :id"),
                        {"id": screening_b},
                    )
                    assert upd_other_scr.rowcount == 0

                    # Denied cross-hospital INSERT into patients (RLS WITH CHECK -> 42501)
                    _assert_denied_42501(
                        conn,
                        lambda: conn.execute(
                            text(
                                "INSERT INTO public.patients "
                                "(id, hospital_id, created_by_doctor_id, hospital_patient_id, full_name, age, sex, created_at, updated_at) "
                                "VALUES (:id, :hid, :did, :hpid, 'Forbidden Cross-Hospital', 50, 'Male', :ts, :ts)"
                            ),
                            {
                                "id": str(uuid.uuid4()),
                                "hid": hosp_b,
                                "did": doc_a_active,
                                "hpid": f"SYN-CROSS-{uuid.uuid4().hex[:8]}",
                                "ts": now,
                            },
                        ),
                        "Active Doctor A INSERT into Hospital B patients",
                    )

                    # Denied cross-hospital INSERT into screening_records (RLS WITH CHECK -> 42501)
                    _assert_denied_42501(
                        conn,
                        lambda: conn.execute(
                            text(
                                "INSERT INTO public.screening_records "
                                "(id, reference_id, hospital_id, patient_id, doctor_id, eye, screened_at, "
                                " predicted_grade, predicted_label, confidence, probabilities_json, "
                                " model_architecture, status, is_uncertain, quality_passed, "
                                " doctor_note, clinician_reviewed, created_at, updated_at) "
                                "VALUES (:id, :ref, :hid, :pid, :did, 'Right Eye (OD)', :ts, "
                                " 0, 'No DR', 0.9, CAST(:probs AS json), "
                                " 'efficientnet_b0', 'completed', false, true, 'Forbidden', false, :ts, :ts)"
                            ),
                            {
                                "id": str(uuid.uuid4()),
                                "ref": f"SYN-CROSS-SCR-{uuid.uuid4().hex[:8]}",
                                "hid": hosp_b,
                                "pid": patient_b,
                                "did": doc_a_active,
                                "ts": now,
                                "probs": probs_json,
                            },
                        ),
                        "Active Doctor A INSERT into Hospital B screening_records",
                    )

                    # Denied hospital reassignment UPDATE (RLS WITH CHECK -> 42501)
                    _assert_denied_42501(
                        conn,
                        lambda: conn.execute(
                            text("UPDATE public.patients SET hospital_id = :hb WHERE id = :id"),
                            {"hb": hosp_b, "id": patient_a},
                        ),
                        "Active Doctor A UPDATE patient hospital_id to Hospital B",
                    )

                    # Denied DELETE (no DELETE policy -> 0 rows affected)
                    del_pt = conn.execute(
                        text("DELETE FROM public.patients WHERE id = :id"),
                        {"id": patient_a},
                    )
                    assert del_pt.rowcount == 0
                    del_scr = conn.execute(
                        text("DELETE FROM public.screening_records WHERE id = :id"),
                        {"id": screening_a},
                    )
                    assert del_scr.rowcount == 0

                # -----------------------------------------------------------------
                # Scenario B: Active Hospital Admin A — own hospital doctors allowed, Hospital B denied
                # -----------------------------------------------------------------
                with _rls_context(
                    conn,
                    role="authenticated",
                    hospital_id=hosp_a,
                    doctor_id=admin_a_active,
                    doctor_role="hospital_admin",
                    doctor_status="active",
                ):
                    visible_doctors = {
                        r[0] for r in conn.execute(text("SELECT id FROM public.doctors")).fetchall()
                    }
                    assert visible_doctors == {
                        doc_a_active,
                        admin_a_active,
                        doc_a_disabled,
                        doc_a_pending,
                    }
                    assert doc_b_active not in visible_doctors

                    # Admin A can approve pending doctor in Hospital A
                    upd_own_doc = conn.execute(
                        text("UPDATE public.doctors SET status = 'active' WHERE id = :id"),
                        {"id": doc_a_pending},
                    )
                    assert upd_own_doc.rowcount == 1

                    # Admin A cannot modify Hospital B doctor
                    upd_other_doc = conn.execute(
                        text("UPDATE public.doctors SET status = 'disabled' WHERE id = :id"),
                        {"id": doc_b_active},
                    )
                    assert upd_other_doc.rowcount == 0

                    # Admin A cannot move own doctor to Hospital B
                    _assert_denied_42501(
                        conn,
                        lambda: conn.execute(
                            text("UPDATE public.doctors SET hospital_id = :hb WHERE id = :id"),
                            {"hb": hosp_b, "id": doc_a_active},
                        ),
                        "Admin A UPDATE doctor hospital_id to Hospital B",
                    )

                # -----------------------------------------------------------------
                # Scenario C: Disabled and Pending Doctors — zero access
                # -----------------------------------------------------------------
                for inactive_id, inactive_status in (
                    (doc_a_disabled, "disabled"),
                    (doc_a_pending, "pending"),
                ):
                    with _rls_context(
                        conn,
                        role="authenticated",
                        hospital_id=hosp_a,
                        doctor_id=inactive_id,
                        doctor_role="doctor",
                        doctor_status=inactive_status,
                    ):
                        for tbl in CLINICAL_TABLES:
                            cnt = conn.execute(text(f"SELECT count(*) FROM public.{tbl}")).scalar()
                            assert cnt == 0, f"{inactive_status} doctor saw {cnt} rows in {tbl}"

                        _assert_denied_42501(
                            conn,
                            lambda: conn.execute(
                                text(
                                    "INSERT INTO public.patients "
                                    "(id, hospital_id, created_by_doctor_id, hospital_patient_id, full_name, age, sex, created_at, updated_at) "
                                    "VALUES (:id, :hid, :did, :hpid, 'Inactive Insert', 40, 'Male', :ts, :ts)"
                                ),
                                {
                                    "id": str(uuid.uuid4()),
                                    "hid": hosp_a,
                                    "did": inactive_id,
                                    "hpid": f"SYN-INACT-{uuid.uuid4().hex[:8]}",
                                    "ts": now,
                                },
                            ),
                            f"{inactive_status} doctor INSERT into Hospital A patients",
                        )

                # -----------------------------------------------------------------
                # Scenario D: Missing / unset session context — zero access
                # -----------------------------------------------------------------
                with _rls_context(conn, role="authenticated"):
                    for tbl in CLINICAL_TABLES:
                        cnt = conn.execute(text(f"SELECT count(*) FROM public.{tbl}")).scalar()
                        assert cnt == 0, f"Unset context saw {cnt} rows in {tbl}"

                # -----------------------------------------------------------------
                # Scenario E: Anonymous (`anon`) role — permission denied (REVOKE ALL)
                # -----------------------------------------------------------------
                with _rls_context(conn, role="anon"):
                    assert conn.execute(text("SELECT current_user")).scalar() == "anon"
                    for tbl in CLINICAL_TABLES:
                        _assert_denied_42501(
                            conn,
                            lambda t=tbl: conn.execute(text(f"SELECT count(*) FROM public.{t}")).scalar(),
                            f"anon SELECT on public.{tbl}",
                        )
            finally:
                # Unconditional outer rollback — wipes all synthetic rows and temporary grants
                outer_tx.rollback()

        # 3. Post-rollback verification on a fresh connection
        with engine.connect() as post_conn:
            assert (
                post_conn.execute(
                    text("SELECT count(*) FROM public.hospitals WHERE id IN (:a, :b)"),
                    {"a": hosp_a, "b": hosp_b},
                ).scalar()
                == 0
            )
            assert (
                post_conn.execute(
                    text("SELECT count(*) FROM public.patients WHERE id IN (:a, :b)"),
                    {"a": patient_a, "b": patient_b},
                ).scalar()
                == 0
            )
            assert (
                post_conn.execute(
                    text("SELECT count(*) FROM public.screening_records WHERE id IN (:a, :b)"),
                    {"a": screening_a, "b": screening_b},
                ).scalar()
                == 0
            )
            assert (
                post_conn.execute(
                    text("SELECT count(*) FROM public.revoked_tokens WHERE jti = :jti"),
                    {"jti": jti_a},
                ).scalar()
                == 0
            )
            post_grants = set(
                post_conn.execute(
                    text(
                        "SELECT grantee, table_name, privilege_type "
                        "FROM information_schema.role_table_grants "
                        "WHERE table_schema = 'public' AND grantee IN ('authenticated', 'anon') "
                        "AND table_name IN ('hospitals','doctors','revoked_tokens','patients','screening_records')"
                    )
                ).fetchall()
            )
            assert post_grants == baseline_grants, (
                f"Temporary grants were not cleanly rolled back: diff={post_grants ^ baseline_grants}"
            )
    finally:
        engine.dispose()
