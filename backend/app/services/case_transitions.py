"""Versioned case transitions. Callers commit state and evidence together."""

import hashlib
import uuid
from datetime import datetime

from fastapi import HTTPException
from pydantic import ValidationError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import Complaint, ComplaintStatus
from app.models.resolution import GuardrailStatus, Resolution
from app.models.review_event import ReviewEvent
from app.schemas.guardrails import GuardrailChecks

TERMINAL_STATUSES = {ComplaintStatus.response_approved, ComplaintStatus.resolved}


async def lock_case(session: AsyncSession, complaint_id: uuid.UUID) -> Complaint | None:
    return (
        await session.exec(
            select(Complaint)
            .where(Complaint.id == complaint_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).one_or_none()


def advance_case(complaint: Complaint, *, inputs_changed: bool = False) -> None:
    complaint.case_version += 1
    if inputs_changed:
        complaint.input_revision += 1
    complaint.updated_at = datetime.utcnow()


def conflict(reason: str) -> HTTPException:
    return HTTPException(
        409, f"{reason}. Reload the current draft and review it before submitting again."
    )


def draft_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def latest_resolution(session: AsyncSession, complaint_id: uuid.UUID) -> Resolution | None:
    return (
        await session.exec(
            select(Resolution)
            .where(Resolution.complaint_id == complaint_id)
            .order_by(Resolution.version.desc())
            .limit(1)
        )
    ).first()


async def save_manual_revision(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    author_id: uuid.UUID,
    *,
    expected_case_version: int,
    base_resolution_id: uuid.UUID | None,
    draft_text: str,
    reason: str,
) -> tuple[Complaint, Resolution]:
    complaint = await lock_case(session, complaint_id)
    if complaint is None:
        raise HTTPException(404, "Complaint not found")
    if complaint.case_version != expected_case_version:
        raise conflict("The case changed since the draft editor was opened")
    if complaint.status in TERMINAL_STATUSES or complaint.legacy_approval_outcome_unknown:
        raise conflict("A response has already been approved")
    if (
        await session.exec(
            select(ReviewEvent.id)
            .where(ReviewEvent.complaint_id == complaint_id, ReviewEvent.action == "approved")
            .limit(1)
        )
    ).first() is not None:
        raise conflict("A response has already been approved")
    latest = await latest_resolution(session, complaint_id)
    if (latest.id if latest is not None else None) != base_resolution_id:
        raise conflict("The selected base draft is no longer current for this case")

    resolution = Resolution(
        complaint_id=complaint_id,
        version=latest.version + 1 if latest is not None else 1,
        input_revision=complaint.input_revision,
        draft_text=draft_text,
        author_id=author_id,
        author_reason=reason,
        guardrail_status=GuardrailStatus.pending,
    )
    complaint.status = ComplaintStatus.draft_ready
    advance_case(complaint)
    session.add(complaint)
    session.add(resolution)
    return complaint, resolution


async def review_revision(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    resolution_id: uuid.UUID,
    expected_case_version: int,
    user_id: uuid.UUID,
    *,
    action: str,
    feedback: str | None = None,
    confirm_manual_review: bool = False,
) -> tuple[Complaint, Resolution, ReviewEvent]:
    complaint = await lock_case(session, complaint_id)
    if complaint is None:
        raise HTTPException(404, "Complaint not found")
    if complaint.case_version != expected_case_version:
        raise conflict("The case changed since this draft was displayed")
    if complaint.status in TERMINAL_STATUSES or complaint.legacy_approval_outcome_unknown:
        raise conflict("A response has already been approved")
    resolution = await session.get(Resolution, resolution_id)
    if resolution is None or resolution.complaint_id != complaint_id:
        raise conflict("The selected draft does not belong to this case")
    latest = (
        await session.exec(
            select(Resolution.id)
            .where(Resolution.complaint_id == complaint_id)
            .order_by(Resolution.version.desc())
            .limit(1)
        )
    ).first()
    if latest != resolution_id or resolution.input_revision != complaint.input_revision:
        raise conflict("The selected draft is no longer current")
    if (
        await session.exec(select(ReviewEvent.id).where(ReviewEvent.resolution_id == resolution_id))
    ).first() is not None:
        raise conflict("This draft has already been reviewed")
    if complaint.status not in {ComplaintStatus.draft_ready, ComplaintStatus.needs_review}:
        raise conflict("The case is not awaiting review")
    if action not in {"approved", "rejected"}:
        raise ValueError("Unsupported review action")
    if resolution.author_id is not None:
        if action == "rejected":
            raise conflict("Save a new manual revision to revise this draft")
        if not confirm_manual_review:
            raise conflict("Confirm that you reviewed the exact manual draft")
        if resolution.guardrail_status != GuardrailStatus.pending:
            raise conflict("The manual draft has an unexpected guardrail state")
    elif action == "approved":
        if resolution.guardrail_status != GuardrailStatus.passed or resolution.guardrail_violations:
            raise conflict("The draft did not pass guardrails. Reject it with feedback")
        # Preserve the existing review contract for pre-migration aggregate
        # verdicts. A recorded layer result must agree with the overall verdict.
        if resolution.guardrail_checks is not None:
            try:
                checks = GuardrailChecks.model_validate(resolution.guardrail_checks)
            except ValidationError:
                raise conflict("The draft has invalid check results") from None
            if not checks.passed or not checks.matches_text(resolution.draft_text):
                raise conflict("The draft has conflicting check results")
    advance_case(complaint)
    complaint.status = (
        ComplaintStatus.response_approved
        if action == "approved"
        else ComplaintStatus.agent_triggered
    )
    event = ReviewEvent(
        complaint_id=complaint_id,
        resolution_id=resolution_id,
        user_id=user_id,
        action=action,
        expected_case_version=expected_case_version,
        case_version=complaint.case_version,
        input_revision=complaint.input_revision,
        draft_sha256=draft_sha256(resolution.draft_text),
        feedback=feedback,
    )
    session.add(complaint)
    session.add(event)
    return complaint, resolution, event


def message_versions(fields: dict[str, str]) -> tuple[int, int] | None:
    """Legacy messages cannot prove which case snapshot requested inference."""
    try:
        values = (int(fields["expected_case_version"]), int(fields["input_revision"]))
    except (KeyError, TypeError, ValueError):
        return None
    return values if all(value >= 1 for value in values) else None
