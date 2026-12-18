"""Record simulated delivery and staff-selected case outcomes.

Revision ID: d3b7c2e4a891
Revises: b5a1e8c4d902
"""

import sqlalchemy as sa
from alembic import op

revision = "d3b7c2e4a891"
down_revision = "b5a1e8c4d902"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("complaints", sa.Column("response_delivered_at", sa.DateTime(), nullable=True))
    op.add_column("complaints", sa.Column("closed_at", sa.DateTime(), nullable=True))
    op.add_column("complaints", sa.Column("outcome", sa.String(50), nullable=True))
    op.create_check_constraint(
        "ck_complaint_delivery_requires_approval",
        "complaints",
        "response_delivered_at IS NULL OR status = 'response_approved'",
    )
    op.create_check_constraint(
        "ck_complaint_closure_requires_delivery_and_outcome",
        "complaints",
        "(closed_at IS NULL AND outcome IS NULL) OR "
        "(closed_at IS NOT NULL AND outcome IS NOT NULL AND "
        "outcome IN ('remediated', 'no_remediation', 'unknown') AND "
        "response_delivered_at IS NOT NULL AND closed_at >= response_delivered_at)",
    )


def downgrade() -> None:
    recorded = op.get_bind().scalar(
        sa.text("SELECT EXISTS (SELECT 1 FROM complaints WHERE response_delivered_at IS NOT NULL)")
    )
    if recorded:
        raise RuntimeError("Refusing to remove case delivery and outcome history; use a compatible forward migration")
    op.drop_constraint("ck_complaint_closure_requires_delivery_and_outcome", "complaints", type_="check")
    op.drop_constraint("ck_complaint_delivery_requires_approval", "complaints", type_="check")
    op.drop_column("complaints", "outcome")
    op.drop_column("complaints", "closed_at")
    op.drop_column("complaints", "response_delivered_at")
