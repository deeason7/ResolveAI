"""Persist the author and reason for a manually saved draft revision.

Revision ID: b5a1e8c4d902
Revises: f7c5b0e3d816
"""

import sqlalchemy as sa
from alembic import op

revision = "b5a1e8c4d902"
down_revision = "f7c5b0e3d816"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("resolutions", sa.Column("author_id", sa.Uuid(), nullable=True))
    op.add_column("resolutions", sa.Column("author_reason", sa.String(500), nullable=True))
    op.create_foreign_key("fk_resolution_author", "resolutions", "users", ["author_id"], ["id"])
    op.create_check_constraint(
        "ck_resolution_manual_authorship",
        "resolutions",
        "(author_id IS NULL AND author_reason IS NULL) OR "
        "(author_id IS NOT NULL AND author_reason IS NOT NULL AND "
        "length(trim(author_reason)) > 0 AND guardrail_status = 'pending' "
        "AND NOT legacy_provenance)",
    )


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT EXISTS (SELECT 1 FROM resolutions WHERE author_id IS NOT NULL)")):
        raise RuntimeError("Refusing to remove manual draft authorship; use a compatible forward migration")
    op.drop_constraint("ck_resolution_manual_authorship", "resolutions", type_="check")
    op.drop_constraint("fk_resolution_author", "resolutions", type_="foreignkey")
    op.drop_column("resolutions", "author_reason")
    op.drop_column("resolutions", "author_id")
