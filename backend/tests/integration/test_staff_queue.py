"""Exercise the filtered work queue against committed case and job transitions."""

import pytest
from sqlalchemy import text

from app.models.complaint import CaseOutcome, Complaint, ComplaintStatus
from app.models.job import JobKind, JobStatus
from app.schemas.case_outcome import CaseClosureRequest, CaseDeliveryRequest
from app.schemas.complaint import WorkView
from app.services.case_outcome import record_case_outcome
from app.services.case_transitions import (
    advance_case,
    lock_case,
    review_revision,
    save_manual_revision,
)
from app.services.jobs import enqueue_job
from app.services.work_queue import staff_queue
from tests.integration.test_review_concurrency import seed
from tests.test_api_resolutions import _DUMMY_USER

pytestmark = pytest.mark.postgres


async def page(factory, view, **kwargs):
    async with factory() as session:
        await session.exec(text("SET TRANSACTION READ ONLY"))
        return await staff_queue(session, view, [], limit=1, offset=kwargs.get("offset", 0))


async def test_stale_draft_repaired_manually_then_approved_delivered_and_closed(pg_sessionmaker):
    case, draft = await seed(pg_sessionmaker)
    async with pg_sessionmaker() as writer:
        current = await lock_case(writer, case.id)
        advance_case(current, inputs_changed=True)
        await writer.flush()
        # An uncommitted change cannot mix an old draft with a newer case version.
        snapshot = await page(pg_sessionmaker, WorkView.ready)
        assert snapshot.total == 1 and snapshot.items[0].case_version == case.case_version
        assert snapshot.items[0].next_action == "Review the latest text"
        await writer.commit()

    assert (await page(pg_sessionmaker, WorkView.ready)).total == 0
    blocked = await page(pg_sessionmaker, WorkView.blocked)
    assert blocked.total == 1 and blocked.items[0].work_reason == "Case inputs changed"
    reviewer = _DUMMY_USER.id
    async with pg_sessionmaker() as writer:
        _, revised = await save_manual_revision(
            writer,
            case.id,
            reviewer,
            expected_case_version=blocked.items[0].case_version,
            base_resolution_id=draft.id,
            draft_text="Updated response.",
            reason="New inputs reviewed",
        )
        await writer.commit()
    ready = await page(pg_sessionmaker, WorkView.ready)
    assert ready.total == 1 and ready.counts[WorkView.blocked] == 0
    assert ready.items[0].next_action == "Review the latest text"

    async with pg_sessionmaker() as writer:
        await review_revision(
            writer,
            case.id,
            revised.id,
            ready.items[0].case_version,
            reviewer,
            action="approved",
            confirm_manual_review=True,
        )
        await writer.commit()
    for expected, request, extra in (
        ("Record simulated delivery", CaseDeliveryRequest, {}),
        ("Record the outcome", CaseClosureRequest, {"outcome": CaseOutcome.unknown}),
    ):
        status = await page(pg_sessionmaker, WorkView.ready)
        assert status.items[0].next_action == expected and status.counts[WorkView.completed] == 0
        async with pg_sessionmaker() as writer:
            await record_case_outcome(
                writer,
                case.id,
                reviewer,
                request(
                    resolution_id=revised.id,
                    expected_case_version=status.items[0].case_version,
                    reason="Synthetic rehearsal",
                    **extra,
                ),
            )
            await writer.commit()

    closed = await page(pg_sessionmaker, WorkView.completed)
    assert closed.total == 1 and closed.counts[WorkView.ready] == 0
    assert closed.items[0].outcome == CaseOutcome.unknown
    assert closed.items[0].closed_at >= closed.items[0].response_delivered_at


async def test_public_rows_and_failed_index_do_not_displace_current_work(pg_sessionmaker):
    case, _ = await seed(pg_sessionmaker, draft=False)
    async with pg_sessionmaker() as session:
        session.add_all(
            [
                Complaint(
                    cfpb_complaint_id=str(i),
                    narrative="Public example",
                    status=ComplaintStatus.classified,
                    priority_score=1,
                )
                for i in range(55)
            ]
        )
        index = await enqueue_job(session, case, JobKind.index)
        index.status = JobStatus.failed
        await session.commit()
    first = await page(pg_sessionmaker, WorkView.ready)
    assert first.total == 1 and first.items[0].id == case.id
    assert first.counts[WorkView.blocked] == 0
    empty = await page(pg_sessionmaker, WorkView.ready, offset=2)
    assert not empty.items and empty.counts == first.counts
    imports = await page(pg_sessionmaker, WorkView.public, offset=54)
    assert imports.total == 55 and imports.items[0].work_reason == "Public report"
    async with pg_sessionmaker() as session:
        await enqueue_job(session, case, JobKind.resolution)
        await session.commit()
    processing = await page(pg_sessionmaker, WorkView.processing)
    assert processing.total == 1 and processing.counts[WorkView.ready] == 0
    assert processing.items[0].id == case.id
