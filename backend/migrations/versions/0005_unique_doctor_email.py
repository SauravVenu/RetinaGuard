"""Enforce global case-insensitive uniqueness on doctors.email across all hospitals.

Revision ID: 0005_unique_doctor_email
Revises: 0004_rejected_doctor_status
Create Date: 2026-12-20

Safety notes:
- Before normalizing existing non-null emails, upgrade() detects whether
  ``lower(trim(email))`` would produce duplicate non-null email addresses across
  any hospitals and aborts with a clear error BEFORE modifying any records.
- NULL emails are preserved as NULL and are excluded from the partial unique
  index (``WHERE email IS NOT NULL``).
- Accounts are never silently deleted, merged, or reassigned.
- Irreversibility note: downgrade() drops ``uq_doctors_email_lower``, but cannot
  restore previous ``doctors.email`` capitalization or surrounding whitespace
  once upgrade() has normalized existing non-null values.
"""

from __future__ import annotations

from alembic import context, op
import sqlalchemy as sa

revision = "0005_unique_doctor_email"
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
        SELECT lower(trim(email))
        FROM doctors
        WHERE email IS NOT NULL
        GROUP BY lower(trim(email))
        HAVING COUNT(*) > 1
    ) AS duplicate_emails;

    IF dup_groups > 0 THEN
        RAISE EXCEPTION 'Migration 0005_unique_doctor_email aborted before modifying any records: normalizing doctors.email (lower(trim(email))) would produce % duplicate non-null email group(s). Resolve duplicate doctor accounts manually before re-running alembic upgrade head.', dup_groups;
    END IF;
END $$
""".strip()


def _assert_no_normalized_email_duplicates() -> None:
    """Fail closed before modifying any rows if normalization would cause collisions."""
    if context.is_offline_mode():
        bind = op.get_bind()
        if bind.dialect.name == "postgresql":
            op.execute(_POSTGRES_DUPLICATE_GUARD_SQL)
        return

    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT lower(trim(email)) AS normalized_email, COUNT(*) AS account_count "
            "FROM doctors "
            "WHERE email IS NOT NULL "
            "GROUP BY lower(trim(email)) "
            "HAVING COUNT(*) > 1"
        )
    ).fetchall()

    if rows:
        dup_groups = len(rows)
        affected_accounts = sum(int(row[1]) for row in rows)
        raise RuntimeError(
            "Migration 0005_unique_doctor_email aborted before modifying any records: "
            f"normalizing doctors.email (lower(trim(email))) would produce {dup_groups} "
            f"duplicate non-null email group(s) affecting {affected_accounts} account(s). "
            "Inspect and resolve duplicate doctor accounts manually (this migration does not "
            "delete, merge, or reassign accounts), then re-run `alembic upgrade head`."
        )


def upgrade() -> None:
    _assert_no_normalized_email_duplicates()
    op.execute("UPDATE doctors SET email = lower(trim(email)) WHERE email IS NOT NULL")
    op.create_index(
        "uq_doctors_email_lower",
        "doctors",
        [sa.text("lower(email)")],
        unique=True,
        postgresql_where=sa.text("email IS NOT NULL"),
        sqlite_where=sa.text("email IS NOT NULL"),
    )


def downgrade() -> None:
    """Remove the case-insensitive unique email index.

    Note: Dropping ``uq_doctors_email_lower`` restores the prior schema, but
    cannot restore previous ``doctors.email`` capitalization or whitespace if
    normalization already ran during upgrade().
    """
    op.drop_index("uq_doctors_email_lower", table_name="doctors")
