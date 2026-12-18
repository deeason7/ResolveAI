"""Human triage retains its provenance and respects reviewed drafts."""

import uuid
from datetime import datetime
from unittest.mock import Mock

import pytest
from sqlmodel import select

from app.core.security import create_access_token
from app.database import AsyncSessionLocal
from app.models.audit_log import AuditLog
from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.models.resolution import GuardrailStatus, Resolution
from app.models.user import User, UserRole
from app.services.jobs import claim_job, enqueue_job
from app.workers.classification_worker import ClassificationWorker

_LABELS = {
    "expected_case_version": 1,
    "sentiment": "negative",
    "intent": "dispute_resolution",
    "urgency": 5,
    "reason": "  Synthetic dispute evidence.  ",
}


def _path(complaint_id):
    return f"/api/v1/complaints/{complaint_id}/classification"


async def _seed(*, status=ComplaintStatus.pending, draft_input=None, classification_job=False):
    async with AsyncSessionLocal() as session:
        writer = User(
            email="manual-triage@test.com",
            full_name="Synthetic reviewer",
            hashed_password="unused",
            role=UserRole.analyst,
        )
        complaint = Complaint(
            narrative="A synthetic fee dispute that needs analyst triage.",
            status=status,
            input_revision=2,
            sentiment="neutral",
            intent="information_request",
            urgency=2,
            priority_score=0.175,
            classification_outcome=ClassificationState.unavailable,
            classification_source="groq",
            classification_stale=True,
            classification_attempted_at=datetime(2026, 1, 1),
            classification_error="providers_unavailable",
            classification_latency_ms=123,
            classification_was_fallback=True,
        )
        session.add_all([writer, complaint])
        await session.flush()
        if draft_input is not None:
            session.add(
                Resolution(
                    complaint_id=complaint.id,
                    input_revision=draft_input,
                    draft_text="This synthetic draft should remain unchanged.",
                    guardrail_status=GuardrailStatus.failed,
                )
            )
        if classification_job:
            await enqueue_job(session, complaint, JobKind.classification)
        await session.commit()
        token = create_access_token(str(writer.id), writer.role.value)
        return writer.id, complaint.id, {"Authorization": f"Bearer {token}"}


async def test_manual_triage_replaces_stale_labels_and_fences_queued_work(client):
    writer_id, complaint_id, headers = await _seed(classification_job=True)

    response = await client.patch(_path(complaint_id), json=_LABELS, headers=headers)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["status"] == "classified"
    assert saved["case_version"] == 2
    assert saved["input_revision"] == 3
    assert saved["classification_outcome"] == saved["classification_source"] == "manual"
    assert saved["classification_stale"] is False
    for field in (
        "classification_attempted_at",
        "classification_error",
        "classification_latency_ms",
        "classification_was_fallback",
    ):
        assert saved[field] is None
    assert saved["classified_at"] == saved["updated_at"]
    assert saved["priority_score"] == pytest.approx(0.85)
    assert {key: saved[key] for key in ("sentiment", "intent", "urgency")} == {
        key: _LABELS[key] for key in ("sentiment", "intent", "urgency")
    }

    replay = await client.patch(
        _path(complaint_id), json={**_LABELS, "urgency": 1}, headers=headers
    )
    assert replay.status_code == 409
    assert "Reload the case" in replay.json()["detail"]

    async with AsyncSessionLocal() as session:
        audits = (await session.exec(select(AuditLog))).all()
        assert len(audits) == 1
        assert audits[0].user_id == writer_id
        assert audits[0].event == "complaint_classified_manually"
        assert audits[0].metadata_ == {
            **_LABELS,
            "reason": _LABELS["reason"].strip(),
            "case_version": 2,
            "input_revision": 3,
            "complaint_id": str(complaint_id),
        }
        jobs = (await session.exec(select(Job))).all()
        assert len(jobs) == 1
        assert jobs[0].kind == JobKind.classification
        job = await claim_job(session, JobKind.classification)
        assert job is not None
        await session.commit()

    classifier = Mock()
    await ClassificationWorker(classifier).process_job(job)
    classifier.classify.assert_not_called()
    async with AsyncSessionLocal() as session:
        assert (await session.get(Job, job.id)).status == JobStatus.superseded
        assert (await session.get(Complaint, complaint_id)).urgency == 5


@pytest.mark.parametrize(
    "status,draft_input",
    [
        (ComplaintStatus.response_approved, None),
        (ComplaintStatus.resolved, None),
        (ComplaintStatus.draft_ready, None),
        (ComplaintStatus.needs_review, 2),
    ],
)
async def test_manual_triage_preserves_approved_cases_and_reviewable_drafts(
    client, status, draft_input
):
    _, complaint_id, headers = await _seed(status=status, draft_input=draft_input)

    response = await client.patch(_path(complaint_id), json=_LABELS, headers=headers)

    assert response.status_code == 409
    async with AsyncSessionLocal() as session:
        complaint = await session.get(Complaint, complaint_id)
        assert complaint.case_version == 1
        assert complaint.input_revision == 2
        assert complaint.status == status
        assert complaint.classification_source == "groq"
        assert (await session.exec(select(AuditLog))).first() is None


@pytest.mark.parametrize("draft_input", [None, 1])
async def test_manual_triage_recovers_a_case_without_a_current_draft(client, draft_input):
    _, complaint_id, headers = await _seed(
        status=ComplaintStatus.needs_review, draft_input=draft_input
    )

    response = await client.patch(_path(complaint_id), json=_LABELS, headers=headers)

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "classified"
    if draft_input is not None:
        async with AsyncSessionLocal() as session:
            draft = (await session.exec(select(Resolution))).one()
            assert draft.input_revision == draft_input
            assert draft.draft_text == "This synthetic draft should remain unchanged."


@pytest.mark.parametrize(
    "invalid",
    [{"reason": "  "}, {"sentiment": "unknown"}, {"urgency": True}, {"expected_case_version": 0}],
)
async def test_manual_triage_validates_its_complete_snapshot(client, invalid):
    _, complaint_id, headers = await _seed()

    response = await client.patch(_path(complaint_id), json={**_LABELS, **invalid}, headers=headers)

    assert response.status_code == 422


async def test_manual_triage_returns_not_found_for_an_unknown_case(client):
    _, _, headers = await _seed()

    response = await client.patch(_path(uuid.uuid4()), json=_LABELS, headers=headers)

    assert response.status_code == 404
