"""Add hospital-scoped patients and screening_records tables.

Revision ID: 0002_patients_and_screenings
Revises: 0001_initial_auth
Create Date: 2026-12-17
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_patients_and_screenings"
down_revision = "0001_initial_auth"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "patients",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_doctor_id", sa.String(length=36), nullable=True),
        sa.Column("hospital_patient_id", sa.String(length=128), nullable=False),
        sa.Column("full_name", sa.String(length=200), nullable=False),
        sa.Column("age", sa.Integer(), nullable=True),
        sa.Column("sex", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "age IS NULL OR (age >= 1 AND age <= 120)",
            name="ck_patients_valid_age",
        ),
        sa.CheckConstraint(
            "sex IS NULL OR sex IN ('Female', 'Male', 'Other')",
            name="ck_patients_valid_sex",
        ),
        sa.ForeignKeyConstraint(["hospital_id"], ["hospitals.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_doctor_id"], ["doctors.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "hospital_id",
            "hospital_patient_id",
            name="uq_patients_hospital_patient_id",
        ),
    )
    op.create_index("ix_patients_hospital_id", "patients", ["hospital_id"], unique=False)
    op.create_index(
        "ix_patients_created_by_doctor_id", "patients", ["created_by_doctor_id"], unique=False
    )
    op.create_index(
        "ix_patients_hospital_patient_id", "patients", ["hospital_patient_id"], unique=False
    )
    op.create_index(
        "ix_patients_hospital_created", "patients", ["hospital_id", "created_at"], unique=False
    )
    op.create_index(
        "ix_patients_hospital_name", "patients", ["hospital_id", "full_name"], unique=False
    )

    op.create_table(
        "screening_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("reference_id", sa.String(length=64), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=36), nullable=False),
        sa.Column("doctor_id", sa.String(length=36), nullable=True),
        sa.Column("eye", sa.String(length=32), nullable=False),
        sa.Column("screened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("predicted_grade", sa.Integer(), nullable=False),
        sa.Column("predicted_label", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("probabilities_json", sa.JSON(), nullable=False),
        sa.Column("model_architecture", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("is_uncertain", sa.Boolean(), nullable=False),
        sa.Column("uncertainty_json", sa.JSON(), nullable=True),
        sa.Column("quality_passed", sa.Boolean(), nullable=False),
        sa.Column("quality_json", sa.JSON(), nullable=True),
        sa.Column("gradcam_storage_ref", sa.String(length=512), nullable=True),
        sa.Column("report_storage_ref", sa.String(length=512), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=True),
        sa.Column("doctor_note", sa.Text(), nullable=False),
        sa.Column("clinician_reviewed", sa.Boolean(), nullable=False),
        sa.Column("clinician_reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "predicted_grade >= 0 AND predicted_grade <= 4",
            name="ck_screenings_valid_grade",
        ),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_screenings_valid_confidence",
        ),
        sa.CheckConstraint(
            "eye IN ('Right Eye (OD)', 'Left Eye (OS)', 'Both / Unspecified')",
            name="ck_screenings_valid_eye",
        ),
        sa.CheckConstraint(
            "status IN ('completed', 'reviewed', 'archived')",
            name="ck_screenings_valid_status",
        ),
        sa.ForeignKeyConstraint(["hospital_id"], ["hospitals.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["doctor_id"], ["doctors.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("reference_id"),
    )
    op.create_index(
        "ix_screening_records_reference_id", "screening_records", ["reference_id"], unique=True
    )
    op.create_index(
        "ix_screening_records_hospital_id", "screening_records", ["hospital_id"], unique=False
    )
    op.create_index(
        "ix_screening_records_patient_id", "screening_records", ["patient_id"], unique=False
    )
    op.create_index(
        "ix_screening_records_doctor_id", "screening_records", ["doctor_id"], unique=False
    )
    op.create_index(
        "ix_screenings_hospital_screened_at",
        "screening_records",
        ["hospital_id", "screened_at"],
        unique=False,
    )
    op.create_index(
        "ix_screenings_patient_screened_at",
        "screening_records",
        ["patient_id", "screened_at"],
        unique=False,
    )
    op.create_index(
        "ix_screenings_hospital_doctor",
        "screening_records",
        ["hospital_id", "doctor_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_screenings_hospital_doctor", table_name="screening_records")
    op.drop_index("ix_screenings_patient_screened_at", table_name="screening_records")
    op.drop_index("ix_screenings_hospital_screened_at", table_name="screening_records")
    op.drop_index("ix_screening_records_doctor_id", table_name="screening_records")
    op.drop_index("ix_screening_records_patient_id", table_name="screening_records")
    op.drop_index("ix_screening_records_hospital_id", table_name="screening_records")
    op.drop_index("ix_screening_records_reference_id", table_name="screening_records")
    op.drop_table("screening_records")

    op.drop_index("ix_patients_hospital_name", table_name="patients")
    op.drop_index("ix_patients_hospital_created", table_name="patients")
    op.drop_index("ix_patients_hospital_patient_id", table_name="patients")
    op.drop_index("ix_patients_created_by_doctor_id", table_name="patients")
    op.drop_index("ix_patients_hospital_id", table_name="patients")
    op.drop_table("patients")
