"""Enforce global case-insensitive uniqueness on doctors.hospital_login_id (Doctor ID).

Revision ID: 0005_unique_doctor_id
Revises: 0004_rejected_doctor_status
Create Date: 2026-12-20

Safety notes:
- Before normalizing existing Doctor IDs, upgrade() checks whether
  ``lower(trim(hospital_login_id))`` would produce duplicate Doctor IDs across
  any hospitals and aborts with a clear error BEFORE modifying any records.
- Accounts are never silently deleted, merged, or reassigned.
- Irreversibility note: downgrade() drops ``uq_doctors_login_id_lower``, but
  cannot restore previous ``doctors.hospital_login_id`` capitalization or
  surrounding whitespace once upgrade() has normalized existing values.
"""

from __future__ import annotations

from alembic import context, op
import sqlalchemy as sa

revision = "0005_unique_doctor_id"
down_revision = "0004_rejected_doctor_status"
branch_labels = None
depends_on = None

_POSTGRES_DUPLICATE_GUARD_SQL = """
DO $$
DECLARE
    dup_groups INTEGER;
BEGIN
    SELECT COUNT(*) INTO dup_groups
    FROM (
        SELECT lower(trim(hospital_login_id))
        FROM doctors
        GROUP BY lower(trim(hospital_login_id))
        HAVING COUNT(*) > 1
    ) AS duplicate_doctor_ids;

    IF dup_groups > 0 THEN
        RAISE EXCEPTION 'Migration 0005_unique_doctor_id aborted before modifying any records: normalizing doctors.hospital_login_id would produce % duplicate Doctor ID group(s). Resolve duplicate doctor accounts manually before re-running alembic upgrade head.', dup_groups;
    END IF;
END $$
""".strip()


def _assert_no_normalized_doctor_id_duplicates() -> None:
    """Fail closed before modifying any rows if normalization would cause collisions."""
    if context.is_offline_mode():
        bind = op.get_bind()
        if bind.dialect.name == "postgresql":
            op.execute(_POSTGRES_DUPLICATE_GUARD_SQL)
        return

    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT lower(trim(hospital_login_id)) AS normalized_id, COUNT(*) AS account_count "
            "FROM doctors "
            "GROUP BY lower(trim(hospital_login_id)) "
            "HAVING COUNT(*) > 1"
        )
    ).fetchall()

    if rows:
        dup_groups = len(rows)
        affected_accounts = sum(int(row[1]) for row in rows)
        raise RuntimeError(
            "Migration 0005_unique_doctor_id aborted before modifying any records: "
            f"normalizing doctors.hospital_login_id would produce {dup_groups} "
            f"duplicate Doctor ID group(s) affecting {affected_accounts} account(s). "
            "Inspect and resolve duplicate doctor accounts manually (this migration does not "
            "delete, merge, or reassign accounts), then re-run `alembic upgrade head`."
        )


def upgrade() -> None:
    _assert_no_normalized_doctor_id_duplicates()
    op.execute("UPDATE doctors SET hospital_login_id = upper(trim(hospital_login_id))")
    op.create_index(
        "uq_doctors_login_id_lower",
        "doctors",
        [sa.text("lower(hospital_login_id)")],
        unique=True,
    )


def downgrade() -> None:
    """Remove the case-insensitive global unique Doctor ID index.

    Note: Dropping ``uq_doctors_login_id_lower`` restores the prior schema, but
    cannot restore previous ``doctors.hospital_login_id`` capitalization or
    surrounding whitespace if normalization already ran during upgrade().
    """
    op.drop_index("uq_doctors_login_id_lower", table_name="doctors")
