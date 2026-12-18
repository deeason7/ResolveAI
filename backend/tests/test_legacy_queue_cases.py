"""Case reconciliation reports match current durable intents without editing cases."""

import uuid

import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.database import engine
from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.services.legacy_queue_inventory import inventory_cases


@pytest_asyncio.fixture
async def sessions(client):
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def make_job(case, kind, *, case_version=None, input_revision=None, status=JobStatus.queued):
    job_id = uuid.uuid4()
    return Job(
        id=job_id,
        kind=kind,
        complaint_id=case.id,
        case_version=case.case_version if case_version is None else case_version,
        input_revision=case.input_revision if input_revision is None else input_revision,
        status=status,
        idempotency_key=f"synthetic:{job_id}",
        payload={"feedback": "Synthetic feedback for the private job payload"},
    )


async def stored_state(session):
    cases = (await session.exec(select(Complaint).order_by(Complaint.id))).all()
    jobs = (await session.exec(select(Job).order_by(Job.id))).all()
    return [case.model_dump() for case in cases], [job.model_dump() for job in jobs]


async def test_current_main_intent_matches_both_versions_and_kind(sessions):
    narrative = "Synthetic narrative for the private complaint record"
    pending = Complaint(
        id=uuid.UUID(int=1),
        narrative=narrative,
        case_version=3,
        input_revision=2,
    )
    escalated = Complaint(
        id=uuid.UUID(int=2),
        narrative=narrative,
        status=ComplaintStatus.escalated,
        classification_outcome=ClassificationState.unavailable,
        classification_stale=True,
        case_version=3,
        input_revision=2,
    )
    triggered = Complaint(
        id=uuid.UUID(int=3),
        narrative=narrative,
        status=ComplaintStatus.agent_triggered,
        classification_outcome=ClassificationState.succeeded,
        case_version=4,
        input_revision=2,
    )
    classification = make_job(pending, JobKind.classification)
    resolution = make_job(triggered, JobKind.resolution, status=JobStatus.failed)
    async with sessions() as session:
        session.add_all([pending, escalated, triggered])
        await session.flush()
        session.add_all(
            [
                classification,
                make_job(pending, JobKind.classification, case_version=2),
                make_job(pending, JobKind.index),
                make_job(escalated, JobKind.resolution, case_version=2),
                make_job(escalated, JobKind.resolution, input_revision=1),
                make_job(escalated, JobKind.classification),
                resolution,
            ]
        )
        await session.commit()

    async with sessions() as session:
        before = await stored_state(session)

    async with sessions() as session:
        report = await inventory_cases(session, limit=10)
        # Persist any accidental writes so the subsequent snapshot can detect them.
        await session.commit()

    async with sessions() as session:
        assert await stored_state(session) == before

    assert report == {
        "cases": [
            {
                "complaint_id": str(pending.id),
                "case_version": 3,
                "input_revision": 2,
                "status": "pending",
                "classification_outcome": "pending",
                "classification_stale": False,
                "expected_job_kind": "classification",
                "job_id": str(classification.id),
                "job_status": "queued",
            },
            {
                "complaint_id": str(escalated.id),
                "case_version": 3,
                "input_revision": 2,
                "status": "escalated",
                "classification_outcome": "unavailable",
                "classification_stale": True,
                "expected_job_kind": "resolution",
                "job_id": None,
                "job_status": None,
            },
            {
                "complaint_id": str(triggered.id),
                "case_version": 4,
                "input_revision": 2,
                "status": "agent_triggered",
                "classification_outcome": "succeeded",
                "classification_stale": False,
                "expected_job_kind": "resolution",
                "job_id": str(resolution.id),
                "job_status": "failed",
            },
        ],
        "next_after": None,
    }


async def test_cursor_advances_over_eligible_cases_and_excludes_review_states(sessions):
    statuses = (
        ComplaintStatus.pending,
        ComplaintStatus.needs_review,
        ComplaintStatus.escalated,
        ComplaintStatus.response_approved,
        ComplaintStatus.agent_triggered,
        ComplaintStatus.resolved,
        ComplaintStatus.pending,
        ComplaintStatus.draft_ready,
        ComplaintStatus.classified,
    )
    cases = [
        Complaint(id=uuid.UUID(int=number), narrative="Synthetic case", status=status)
        for number, status in enumerate(statuses, start=1)
    ]
    async with sessions() as session:
        session.add_all(reversed(cases))
        await session.flush()
        session.add_all(make_job(case, JobKind.resolution) for case in cases)
        await session.commit()

    async with sessions() as session:
        first = await inventory_cases(session, limit=2)
        second = await inventory_cases(session, limit=2, after=uuid.UUID(first["next_after"]))
        past_end = await inventory_cases(session, limit=2, after=cases[6].id)

    assert [case["complaint_id"] for case in first["cases"]] == [str(cases[0].id), str(cases[2].id)]
    assert first["next_after"] == str(cases[2].id)
    assert [case["complaint_id"] for case in second["cases"]] == [
        str(cases[4].id),
        str(cases[6].id),
    ]
    assert second["next_after"] is None
    assert past_end == {"cases": [], "next_after": None}
