"""Provider-free review and case completion on PostgreSQL."""

import asyncio
import hashlib
import uuid
from types import SimpleNamespace

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient
from sqlmodel import select

from app.models.audit_log import AuditLog
from app.models.complaint import Complaint, ComplaintStatus
from app.models.job import Job, JobKind
from app.models.resolution import Resolution
from app.models.review_event import ReviewEvent
from app.models.user import User, UserRole
from tests.test_api_resolutions import _build_app

pytestmark = pytest.mark.postgres


async def test_two_staff_complete_manual_response_without_a_provider(pg_sessionmaker):
    author = SimpleNamespace(id=uuid.uuid4(), email="author@test.com", role=UserRole.analyst)
    reviewer = SimpleNamespace(id=uuid.uuid4(), email="reviewer@test.com", role=UserRole.analyst)
    async with pg_sessionmaker() as session:
        for user in (author, reviewer):
            session.add(User(**vars(user), full_name="Synthetic staff", hashed_password="unused"))
        await session.commit()

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    author_app = _build_app(pg_sessionmaker, redis, user=author)
    reviewer_app = _build_app(pg_sessionmaker, redis, user=reviewer)
    exact_text = "  Dear reviewer,\r\n\r\nWe reviewed your café receipt.\nThank you.\n"

    async with (
        redis,
        AsyncClient(transport=ASGITransport(app=author_app), base_url="http://test") as writes,
        AsyncClient(transport=ASGITransport(app=reviewer_app), base_url="http://test") as reviews,
    ):
        submitted = await writes.post(
            "/api/v1/complaints/",
            json={"narrative": "A synthetic complaint about a duplicate fee."},
        )
        assert submitted.status_code == 201, submitted.text
        case = submitted.json()
        path = f"/api/v1/resolutions/{case['id']}"

        first = await writes.post(
            f"{path}/manual",
            json={
                "expected_case_version": case["case_version"],
                "base_resolution_id": None,
                "draft_text": "First saved response.",
                "reason": "Draft this response without using inference.",
            },
        )
        assert first.status_code == 201, first.text
        base = first.json()
        early_export = await writes.post(
            f"{path}/export",
            json={"resolution_id": base["id"], "expected_case_version": base["case_version"]},
        )
        assert early_export.status_code == 409

        ready = asyncio.Barrier(2)

        async def concurrent_edit():
            await ready.wait()
            return await writes.post(
                f"{path}/manual",
                json={
                    "expected_case_version": base["case_version"],
                    "base_resolution_id": base["id"],
                    "draft_text": exact_text,
                    "reason": "Save the final wording for review.",
                },
            )

        attempts = await asyncio.wait_for(asyncio.gather(concurrent_edit(), concurrent_edit()), 10)
        assert sorted(result.status_code for result in attempts) == [201, 409]
        shown = (await reviews.get(path)).json()
        assert shown["draft_text"] == exact_text
        assert shown["version"] == 2
        assert shown["author_id"] == str(author.id)
        assert shown["guardrail_status"] == "pending"

        identity = {"resolution_id": shown["id"], "expected_case_version": shown["case_version"]}
        implicit = await reviews.post(f"{path}/approve", json=identity)
        assert implicit.status_code == 409
        approval = await reviews.post(
            f"{path}/approve", json={**identity, "confirm_manual_review": True}
        )
        assert approval.status_code == 200, approval.text
        approved_case_version = approval.json()["case_version"]

        stale = await reviews.post(f"{path}/export", json=identity)
        assert stale.status_code == 409
        older = await reviews.post(
            f"{path}/export",
            json={"resolution_id": base["id"], "expected_case_version": approved_case_version},
        )
        assert older.status_code == 409
        approved_identity = {**identity, "expected_case_version": approved_case_version}
        exported = await reviews.post(f"{path}/export", json=approved_identity)
        assert exported.status_code == 200, exported.text
        assert exported.content == exact_text.encode("utf-8")
        assert exported.headers["content-disposition"] == 'attachment; filename="response-v2.txt"'
        assert exported.headers["content-type"] == "text/plain; charset=utf-8"
        assert exported.headers["cache-control"] == "no-store"

        approved = (await reviews.get(f"/api/v1/complaints/{case['id']}")).json()
        assert approved["response_delivered_at"] is None
        assert approved["closed_at"] is None and approved["outcome"] is None
        queue = await reviews.get("/api/v1/complaints/queue")
        assert [item["id"] for item in queue.json()["items"]] == [case["id"]]
        classifier_queue = await reviews.get(
            "/api/v1/complaints/queue?classification_outcome=pending"
        )
        assert classifier_queue.json()["items"] == []
        closure = {
            **approved_identity,
            "reason": "Synthetic case review finished.",
            "outcome": "unknown",
        }
        premature = await reviews.post(f"{path}/close-case", json=closure)
        assert premature.status_code == 409

        delivery_ready = asyncio.Barrier(2)

        async def record_delivery():
            await delivery_ready.wait()
            return await reviews.post(
                f"{path}/simulate-delivery",
                json={**approved_identity, "reason": "Synthetic response delivery exercise."},
            )

        deliveries = await asyncio.wait_for(
            asyncio.gather(record_delivery(), record_delivery()), 10
        )
        assert sorted(response.status_code for response in deliveries) == [200, 409]
        delivered = next(response.json() for response in deliveries if response.status_code == 200)
        assert delivered["response_delivered_at"] and delivered["closed_at"] is None
        assert delivered["outcome"] is None

        stale_close = await reviews.post(f"{path}/close-case", json=closure)
        assert stale_close.status_code == 409
        closed_response = await reviews.post(
            f"{path}/close-case",
            json={**closure, "expected_case_version": delivered["case_version"]},
        )
        assert closed_response.status_code == 200, closed_response.text
        closed = closed_response.json()
        assert closed["closed_at"] >= closed["response_delivered_at"]
        assert closed["outcome"] == "unknown"
        queue = await reviews.get("/api/v1/complaints/queue")
        assert queue.status_code == 200
        assert queue.json()["items"] == []
        exported_again = await reviews.post(
            f"{path}/export",
            json={**approved_identity, "expected_case_version": closed["case_version"]},
        )
        assert exported_again.content == exported.content

        async with pg_sessionmaker() as session:
            case_row = await session.get(Complaint, uuid.UUID(case["id"]))
            assert case_row.status == ComplaintStatus.response_approved
            jobs = (await session.exec(select(Job))).all()
            assert [job.kind for job in jobs] == [JobKind.classification]
            revisions = (await session.exec(select(Resolution).order_by(Resolution.version))).all()
            assert [row.draft_text for row in revisions] == [base["draft_text"], exact_text]
            event = (await session.exec(select(ReviewEvent))).one()
            assert event.user_id == reviewer.id and event.resolution_id == revisions[1].id
            exports = (
                await session.exec(select(AuditLog).where(AuditLog.event == "resolution_exported"))
            ).all()
            assert len(exports) == 2
            for export in exports:
                assert export.user_id == reviewer.id
                assert export.metadata_["review_event_id"] == str(event.id)
                assert (
                    export.metadata_["draft_sha256"] == hashlib.sha256(exported.content).hexdigest()
                )
                assert "draft_text" not in export.metadata_
            outcome_events = (
                await session.exec(
                    select(AuditLog).where(
                        AuditLog.event.in_(("case_delivery_simulated", "case_closed"))
                    )
                )
            ).all()
            assert len(outcome_events) == 2
            assert {entry.event for entry in outcome_events} == {
                "case_delivery_simulated",
                "case_closed",
            }
            for entry in outcome_events:
                assert entry.user_id == reviewer.id
                assert entry.metadata_["review_event_id"] == str(event.id)
                assert entry.metadata_["reason"]
