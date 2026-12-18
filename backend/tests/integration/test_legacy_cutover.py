"""Rehearse old queue recovery using independent PostgreSQL transactions."""

import asyncio
import hashlib
import json
import os
import uuid
from datetime import datetime
from unittest.mock import Mock
from urllib.parse import urlsplit

import fakeredis.aioredis
import pytest
from redis.asyncio import Redis
from sqlmodel import select

from app.models.complaint import Complaint, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.models.resolution import Resolution
from app.models.review_event import ReviewEvent
from app.models.user import User
from app.schemas.classification import ComplaintClassification
from app.services.classifier import ClassificationOutcome
from app.services.jobs import JobCapacityExceeded, claim_job, enqueue_job
from app.services.legacy_queue_cutover import PAGE_INPUT, apply_plan, build_plan, summarize
from app.services.legacy_queue_inventory import inventory_cases, inventory_stream
from app.workers.classification_worker import ClassificationWorker

pytestmark = pytest.mark.postgres


async def test_stream_cutover_is_idempotent_and_recovers_an_expired_worker(pg_sessionmaker):
    url = os.environ.get("CUTOVER_TEST_REDIS_URL")
    if url:
        target = urlsplit(url)
        assert target.scheme == "redis" and target.hostname in {"127.0.0.1", "::1"} and target.port
    redis = (
        Redis.from_url(url, decode_responses=True)
        if url
        else fakeredis.aioredis.FakeRedis(decode_responses=True)
    )
    stream = f"cutover-test:{uuid.uuid4()}"
    async with pg_sessionmaker() as session:
        pending = Complaint(narrative="Synthetic case accepted by the legacy queue")
        approved = Complaint(narrative="Synthetic approved case", status=ComplaintStatus.resolved)
        session.add_all([pending, approved])
        await session.commit()

    def envelope(complaint, version=1):
        return {
            "complaint_id": str(complaint.id),
            "expected_case_version": str(version),
            "input_revision": "1",
        }

    async with redis:
        await redis.xgroup_create(stream, "classifiers", id="0", mkstream=True)
        trimmed = await redis.xadd(stream, envelope(pending), id="100-0")
        await redis.xreadgroup("classifiers", "stopped-worker", {stream: ">"}, count=1)
        primary = await redis.xadd(stream, envelope(pending), id="100-1")
        await redis.xtrim(stream, minid=primary, approximate=False)
        duplicate = await redis.xadd(stream, envelope(pending), id="100-2")
        await redis.xadd(stream, envelope(pending, version=2))
        await redis.xadd(stream, envelope(approved))
        await redis.xadd(stream, {"complaint_id": str(uuid.uuid4())})
        unread = await inventory_stream(
            redis, stream=stream, group="classifiers", mode="unread", limit=100
        )
        pending_page = await inventory_stream(
            redis, stream=stream, group="classifiers", mode="pending", limit=100
        )
        assert pending_page["entries"][0]["message_id"] == trimmed
        assert pending_page["entries"][0]["payload_state"] == "missing"
        redis_before = (await redis.xinfo_groups(stream), await redis.xrange(stream))

        async with pg_sessionmaker() as session:
            plan = await build_plan(session, PAGE_INPUT.validate_python(unread))
            excluded = await build_plan(session, PAGE_INPUT.validate_python(pending_page))
            assert summarize(excluded.decisions) == {"missing": 1}
            assert summarize(plan.decisions) == {
                "duplicate_intent": 1,
                "enqueue_versioned": 1,
                "missing_case": 1,
                "protected_approval": 1,
                "stale_version": 1,
            }
            assert (await session.exec(select(Job))).all() == []

        ready = asyncio.Barrier(2)

        async def contender():
            async with pg_sessionmaker() as session:
                await ready.wait()
                result = await apply_plan(session, plan, max_pending=10, max_attempts=3)
                await session.commit()
                return result[0].disposition

        outcomes = await asyncio.wait_for(asyncio.gather(contender(), contender()), timeout=10)
        assert sorted(outcomes) == ["enqueued", "existing_job"]
        assert (await redis.xinfo_groups(stream), await redis.xrange(stream)) == redis_before

    async with pg_sessionmaker() as session:
        job = (await session.exec(select(Job))).one()
        assert job.complaint_id == pending.id
        assert job.payload["legacy_cutover"]["message_ids"] == [primary, duplicate]
        first = await claim_job(session, JobKind.classification)
        first_token = first.lease_token
        first.lease_expires_at = datetime(2000, 1, 1)
        await session.commit()
    async with pg_sessionmaker() as session:
        replacement = await claim_job(session, JobKind.classification)
        assert replacement.lease_token != first_token
        assert replacement.total_attempts == 2
        await session.commit()

    classifier = Mock()
    classifier.classify.return_value = ClassificationOutcome(
        classification=ComplaintClassification(
            sentiment="neutral",
            intent="information_request",
            urgency=1,
            reasoning="Synthetic provider result for cutover verification.",
        ),
        provider="fixture",
        model="fixture",
        prompt_tokens=None,
        completion_tokens=None,
        latency_ms=1,
        is_fallback=False,
        succeeded=True,
    )
    await ClassificationWorker(classifier, session_factory=pg_sessionmaker).process_job(replacement)
    async with pg_sessionmaker() as session:
        assert (await session.get(Job, replacement.id)).status == JobStatus.succeeded
        assert (await session.get(Complaint, pending.id)).status == ComplaintStatus.classified
        assert (await session.get(Complaint, approved.id)).status == ComplaintStatus.resolved
        assert len((await session.exec(select(Job).where(Job.kind == JobKind.index))).all()) == 1


async def test_database_plan_skips_imports_and_failed_jobs_and_rechecks_capacity(pg_sessionmaker):
    async with pg_sessionmaker() as session:
        imported = Complaint(narrative="Synthetic historical import", cfpb_complaint_id="12345")
        new_cases = [Complaint(narrative="Synthetic submitted complaint") for _ in range(2)]
        failed_case = Complaint(narrative="Synthetic terminal job failure")
        session.add_all([imported, failed_case, *new_cases])
        failed = await enqueue_job(session, failed_case, JobKind.classification)
        failed.status = JobStatus.failed
        await session.commit()
    async with pg_sessionmaker() as session:
        inventory = await inventory_cases(session, limit=100)
        plan = await build_plan(session, PAGE_INPUT.validate_python(inventory))
        assert summarize(plan.decisions) == {
            "existing_job": 1,
            "historical_without_queue_evidence": 1,
            "recover_current_state": 2,
        }

    async with pg_sessionmaker() as session:
        with pytest.raises(JobCapacityExceeded):
            await apply_plan(session, plan, max_pending=1, max_attempts=3)
        await session.rollback()
        case = await session.get(Complaint, new_cases[0].id)
        case.case_version += 1
        await session.commit()
    async with pg_sessionmaker() as session:
        with pytest.raises(ValueError, match="changed since review"):
            await apply_plan(session, plan, max_pending=10, max_attempts=3)
        await session.rollback()
        assert (await session.exec(select(Job))).one().status == JobStatus.failed


async def test_review_event_binds_regeneration_without_using_stream_feedback(pg_sessionmaker):
    async with pg_sessionmaker() as session:
        reviewer = User(
            email="reviewer@example.com", hashed_password="fixture", full_name="Reviewer"
        )
        case = Complaint(
            narrative="Synthetic disputed submission",
            case_version=2,
            status=ComplaintStatus.agent_triggered,
            sentiment="negative",
            intent="dispute_resolution",
            urgency=5,
        )
        session.add_all([reviewer, case])
        await session.flush()
        draft = Resolution(complaint_id=case.id, draft_text="Exact synthetic draft")
        session.add(draft)
        await session.flush()
        review = ReviewEvent(
            complaint_id=case.id,
            resolution_id=draft.id,
            user_id=reviewer.id,
            action="rejected",
            expected_case_version=1,
            case_version=2,
            input_revision=1,
            draft_sha256=hashlib.sha256(draft.draft_text.encode()).hexdigest(),
            feedback="Canonical reviewer feedback",
        )
        session.add(review)
        await session.commit()

    async with fakeredis.aioredis.FakeRedis(decode_responses=True) as redis:
        await redis.xadd(
            "resolution:queue",
            {
                "complaint_id": str(case.id),
                "expected_case_version": "2",
                "input_revision": "1",
                "feedback": "Untrusted text from the old stream",
            },
        )
        page = await inventory_stream(
            redis, stream="resolution:queue", group="resolvers", mode="unread", limit=10
        )
    async with pg_sessionmaker() as session:
        plan = await build_plan(session, PAGE_INPUT.validate_python(page))
        serialized = json.dumps(plan.model_dump(mode="json"))
        assert "Untrusted text" not in serialized
        assert "Canonical reviewer feedback" not in serialized
        assert plan.decisions[0].review_event_id == review.id
        await apply_plan(session, plan, max_pending=10, max_attempts=3)
        await session.commit()
    async with pg_sessionmaker() as session:
        job = (await session.exec(select(Job))).one()
        assert job.payload["feedback"] == review.feedback
        assert job.review_event_id == review.id
        assert (await session.get(Resolution, draft.id)).draft_text == draft.draft_text
