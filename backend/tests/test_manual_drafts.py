"""Manual drafting and exact review work without classification or inference."""

import hashlib
import uuid

from sqlmodel import select

from app.core.security import create_access_token
from app.database import AsyncSessionLocal
from app.models.audit_log import AuditLog
from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import Job
from app.models.resolution import GuardrailStatus, Resolution
from app.models.review_event import ReviewEvent
from app.models.user import User, UserRole


def _url(complaint_id, action):
    return f"/api/v1/resolutions/{complaint_id}/{action}"


def _manual_body(*, base=None, case_version=1, text="Please review the documented correction."):
    return {
        "expected_case_version": case_version,
        "base_resolution_id": str(base) if base is not None else None,
        "draft_text": text,
        "reason": "  Reviewed the synthetic dispute.  ",
    }


def _authorization(user):
    token = create_access_token(str(user.id), user.role.value)
    return {"Authorization": f"Bearer {token}"}


async def _seed(*, classified=False, existing_draft=False):
    writer = User(
        email="manual-writer@example.com",
        full_name="Synthetic writer",
        hashed_password="unused",
        role=UserRole.analyst,
    )
    viewer = User(
        email="manual-viewer@example.com",
        full_name="Synthetic viewer",
        hashed_password="unused",
        role=UserRole.viewer,
    )
    complaint = Complaint(
        narrative="A synthetic complaint about an account correction.",
        status=(ComplaintStatus.needs_review if existing_draft else ComplaintStatus.pending),
        input_revision=4,
        classification_outcome=(
            ClassificationState.succeeded if classified else ClassificationState.unavailable
        ),
        classification_stale=not classified,
        classification_source="groq" if classified else None,
        sentiment="negative" if classified else None,
        intent="dispute_resolution" if classified else None,
        urgency=2 if classified else None,
    )
    other = Complaint(narrative="A separate synthetic complaint.")
    async with AsyncSessionLocal() as session:
        session.add_all([writer, viewer, complaint, other])
        await session.flush()
        if existing_draft:
            session.add(
                Resolution(
                    complaint_id=complaint.id,
                    input_revision=complaint.input_revision,
                    draft_text="Original generated draft.",
                    guardrail_status=GuardrailStatus.failed,
                )
            )
        await session.commit()
    return complaint, other, writer, viewer


async def test_manual_revisions_stay_immutable_and_accept_only_exact_confirmed_review(client):
    complaint, _, writer, _ = await _seed()
    headers = _authorization(writer)
    manual = _url(complaint.id, "manual")
    approve = _url(complaint.id, "approve")
    first_text = "A first synthetic review draft."
    second_text = "  Résumé of the documented correction.\r\n\r\nThank you.\n"

    initial = await client.post(manual, json=_manual_body(text=first_text), headers=headers)
    assert initial.status_code == 201, initial.text
    first = initial.json()
    assert first["version"] == 1
    assert first["case_version"] == 2
    assert first["input_revision"] == 4
    assert first["guardrail_status"] == "pending"
    assert first["author_id"] == str(writer.id)
    assert first["author_reason"] == "Reviewed the synthetic dispute."

    for body in (_manual_body(base=first["id"]), _manual_body(case_version=2)):
        refused = await client.post(manual, json=body, headers=headers)
        assert refused.status_code == 409

    saved = await client.post(
        manual,
        json=_manual_body(base=first["id"], case_version=2, text=second_text),
        headers=headers,
    )
    assert saved.status_code == 201, saved.text
    second = saved.json()
    assert second["version"] == 2
    assert second["case_version"] == 3
    assert second["input_revision"] == first["input_revision"]
    assert second["draft_text"].encode("utf-8") == second_text.encode("utf-8")

    second_identity = {"resolution_id": second["id"], "expected_case_version": 3}
    no_confirmation = await client.post(approve, json=second_identity, headers=headers)
    assert no_confirmation.status_code == 409
    assert "Confirm" in no_confirmation.json()["detail"]

    stale_decisions = (
        {**second_identity, "resolution_id": first["id"]},
        {**second_identity, "expected_case_version": 2},
    )
    for stale in stale_decisions:
        refused = await client.post(
            approve, json={**stale, "confirm_manual_review": True}, headers=headers
        )
        assert refused.status_code == 409

    approved = await client.post(
        approve, json={**second_identity, "confirm_manual_review": True}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["complaint_status"] == "response_approved"
    assert approved.json()["case_version"] == 4

    terminal_save = await client.post(
        manual, json=_manual_body(base=second["id"], case_version=4), headers=headers
    )
    assert terminal_save.status_code == 409
    history = await client.get(_url(complaint.id, "revisions"), headers=headers)
    assert [(item["id"], item["draft_text"], item["review_action"]) for item in history.json()] == [
        (second["id"], second_text, "approved"),
        (first["id"], first_text, None),
    ]

    exact_digest = hashlib.sha256(second_text.encode("utf-8")).hexdigest()
    async with AsyncSessionLocal() as session:
        event = (await session.exec(select(ReviewEvent))).one()
        assert event.resolution_id == uuid.UUID(second["id"])
        assert event.draft_sha256 == exact_digest
        assert event.user_id == writer.id
        audits = (await session.exec(select(AuditLog))).all()
        saves = [audit for audit in audits if audit.event == "resolution_manual_draft_saved"]
        assert len(saves) == 2
        v2_audit = next(audit for audit in saves if audit.metadata_["version"] == 2)
        assert v2_audit.user_id == writer.id
        assert v2_audit.metadata_["base_resolution_id"] == first["id"]
        assert v2_audit.metadata_["draft_sha256"] == exact_digest
        assert "draft_text" not in v2_audit.metadata_
        approval = next(audit for audit in audits if audit.event == "resolution_approved")
        assert approval.metadata_["manual_review_confirmed"] is True
        assert (await session.exec(select(Job))).all() == []


async def test_manual_save_requires_staff_and_an_explicit_current_same_case_base(client):
    complaint, other, writer, viewer = await _seed()
    manual = _url(complaint.id, "manual")
    headers = _authorization(writer)

    unauthenticated = await client.post(manual, json=_manual_body())
    assert unauthenticated.status_code == 401
    denied = await client.post(manual, json=_manual_body(), headers=_authorization(viewer))
    assert denied.status_code == 403
    missing_base = _manual_body()
    del missing_base["base_resolution_id"]
    invalid = await client.post(manual, json=missing_base, headers=headers)
    assert invalid.status_code == 422
    other_save = await client.post(_url(other.id, "manual"), json=_manual_body(), headers=headers)
    assert other_save.status_code == 201
    wrong_base = await client.post(
        manual, json=_manual_body(base=other_save.json()["id"]), headers=headers
    )
    assert wrong_base.status_code == 409
    async with AsyncSessionLocal() as session:
        assert (await session.get(Complaint, complaint.id)).case_version == 1
        assert (await session.exec(select(Resolution))).one().complaint_id == other.id


async def test_manual_confirmation_does_not_allow_failed_generated_text_or_model_regeneration(
    client,
):
    complaint, _, writer, _ = await _seed(classified=True, existing_draft=True)
    headers = _authorization(writer)
    latest_url = f"/api/v1/resolutions/{complaint.id}"
    generated = (await client.get(latest_url, headers=headers)).json()
    approval = await client.post(
        _url(complaint.id, "approve"),
        json={
            "resolution_id": generated["id"],
            "expected_case_version": generated["case_version"],
            "confirm_manual_review": True,
        },
        headers=headers,
    )
    assert approval.status_code == 409
    assert "guardrails" in approval.json()["detail"]

    response = await client.post(
        _url(complaint.id, "manual"), json=_manual_body(base=generated["id"]), headers=headers
    )
    assert response.status_code == 201, response.text
    manual = response.json()
    assert manual["version"] == 2
    assert manual["author_id"] == str(writer.id)

    generate = await client.post(_url(complaint.id, "generate"), headers=headers)
    assert generate.status_code == 409
    assert "new manual revision" in generate.json()["detail"]
    reject = await client.post(
        _url(complaint.id, "reject"),
        json={
            "resolution_id": manual["id"],
            "expected_case_version": manual["case_version"],
            "feedback": "Please revise this manually composed draft.",
        },
        headers=headers,
    )
    assert reject.status_code == 409
    assert "new manual revision" in reject.json()["detail"]
    async with AsyncSessionLocal() as session:
        assert (await session.exec(select(ReviewEvent))).all() == []
        assert (await session.exec(select(Job))).all() == []
        assert (await session.get(Resolution, uuid.UUID(generated["id"]))).draft_text == (
            "Original generated draft."
        )
