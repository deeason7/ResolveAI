"""Delivery and case outcome survive migration without imputing historical data."""

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.models.complaint import CaseOutcome, Complaint, ComplaintStatus
from app.schemas.complaint import ComplaintPublic, ComplaintQueueItem

pytestmark = pytest.mark.postgres

PRIOR_REVISION = "b5a1e8c4d902"
DELIVERED = datetime(2026, 1, 10, 17)
CLOSED = DELIVERED + timedelta(days=1)


async def test_upgrade_preserves_legacy_status_and_refuses_to_erase_outcome(postgres_database):
    await postgres_database.upgrade(PRIOR_REVISION)
    approved_id, legacy_id = uuid.uuid4(), uuid.uuid4()
    async with postgres_database.engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO complaints"
                " (id, narrative, status, legacy_approval_outcome_unknown, created_at, updated_at)"
                " VALUES (:id, 'Existing synthetic complaint.', :status, :legacy, :now, :now)"
            ),
            [
                {
                    "id": approved_id,
                    "status": "response_approved",
                    "legacy": False,
                    "now": DELIVERED,
                },
                {"id": legacy_id, "status": "resolved", "legacy": True, "now": DELIVERED},
            ],
        )

    await postgres_database.upgrade()
    async with postgres_database.engine.begin() as conn:
        version = await conn.scalar(text("SELECT version_num FROM alembic_version"))
        previous = (
            await conn.execute(
                text(
                    "SELECT id, status, legacy_approval_outcome_unknown, response_delivered_at, closed_at, outcome"
                    " FROM complaints"
                )
            )
        ).all()
        assert set(previous) == {
            (approved_id, "response_approved", False, None, None, None),
            (legacy_id, "resolved", True, None, None, None),
        }
        await conn.execute(
            text(
                "UPDATE complaints SET response_delivered_at = :delivered, closed_at = :closed, outcome = 'unknown'"
                " WHERE id = :id"
            ),
            {"id": approved_id, "delivered": DELIVERED, "closed": CLOSED},
        )

    with pytest.raises(pytest.fail.Exception, match="Refusing to remove case delivery"):
        await postgres_database.downgrade(PRIOR_REVISION)
    async with postgres_database.engine.begin() as conn:
        assert await conn.scalar(text("SELECT version_num FROM alembic_version")) == version
        recorded = await conn.execute(
            text("SELECT response_delivered_at, closed_at, outcome FROM complaints WHERE id = :id"),
            {"id": approved_id},
        )
        assert recorded.one() == (DELIVERED, CLOSED, "unknown")


async def test_database_enforces_delivery_and_closure_shape(pg_sessionmaker):
    async with pg_sessionmaker() as session:
        approved = Complaint(
            narrative="Approved synthetic case.", status=ComplaintStatus.response_approved
        )
        pending = Complaint(narrative="Pending synthetic case.")
        session.add_all([approved, pending])
        await session.commit()

        update = text(
            "UPDATE complaints SET response_delivered_at = :delivered, closed_at = :closed, outcome = :outcome"
            " WHERE id = :id"
        )
        invalid = [
            (pending.id, DELIVERED, None, None),
            (approved.id, None, CLOSED, "unknown"),
            (approved.id, DELIVERED, None, "unknown"),
            (approved.id, DELIVERED, CLOSED, None),
            (approved.id, DELIVERED, CLOSED, "unrecognized"),
            (approved.id, DELIVERED, DELIVERED - timedelta(seconds=1), "unknown"),
        ]
        for case_id, delivered_at, closed_at, outcome in invalid:
            with pytest.raises(IntegrityError) as caught:
                async with session.begin_nested():
                    await session.exec(
                        update,
                        params={
                            "id": case_id,
                            "delivered": delivered_at,
                            "closed": closed_at,
                            "outcome": outcome,
                        },
                    )
            assert caught.value.orig.sqlstate == "23514"

        approved.response_delivered_at = DELIVERED
        approved.closed_at = CLOSED
        approved.outcome = CaseOutcome.remediated
        await session.commit()
        await session.refresh(approved)
        for info in (
            ComplaintPublic.model_validate(approved),
            ComplaintQueueItem.from_complaint(approved),
        ):
            assert info.response_delivered_at == DELIVERED
            assert info.closed_at == CLOSED
            assert info.outcome is CaseOutcome.remediated
