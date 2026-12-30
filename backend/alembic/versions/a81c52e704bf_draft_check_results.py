"""Keep the check results on the immutable draft that was evaluated.

Revision ID: a81c52e704bf
Revises: d3b7c2e4a891
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "a81c52e704bf"
down_revision = "d3b7c2e4a891"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Historical aggregate verdicts cannot establish which layers ran.
    op.add_column("resolutions", sa.Column("guardrail_checks", JSONB(), nullable=True))
    op.create_check_constraint(
        "ck_resolution_check_source",
        "resolutions",
        "guardrail_checks IS NULL OR (author_id IS NULL AND NOT legacy_provenance "
        "AND jsonb_typeof(guardrail_checks) = 'object')",
    )


def downgrade() -> None:
    # Serialize the check with inserts so a concurrently committed draft
    # cannot lose its evidence between the SELECT and DROP COLUMN.
    op.execute("LOCK TABLE resolutions IN ACCESS EXCLUSIVE MODE")
    recorded = op.get_bind().scalar(
        sa.text("SELECT EXISTS (SELECT 1 FROM resolutions WHERE guardrail_checks IS NOT NULL)")
    )
    if recorded:
        raise RuntimeError(
            "Refusing to remove recorded draft checks. Use a compatible forward migration."
        )
    op.drop_constraint("ck_resolution_check_source", "resolutions", type_="check")
    op.drop_column("resolutions", "guardrail_checks")
