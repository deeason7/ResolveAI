"""Persist staff triage against a locked case and its current draft."""

import uuid

from fastapi import HTTPException
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.audit_log import AuditLog
from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.resolution import Resolution
from app.models.review_event import ReviewEvent
from app.schemas.complaint import ManualClassificationRequest
from app.services.case_transitions import TERMINAL_STATUSES, advance_case, lock_case

_SENTIMENT_WEIGHT = {"neutral": 0.0, "negative": 0.5, "extreme_negative": 1.0}


def compute_priority_score(urgency: int, sentiment: str) -> float:
    raw = 0.7 * (urgency - 1) / 4 + 0.3 * _SENTIMENT_WEIGHT.get(sentiment, 0.5)
    return round(max(0.0, min(1.0, raw)), 4)


async def save_manual_classification(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    user_id: uuid.UUID,
    change: ManualClassificationRequest,
) -> Complaint:
    """Save labels and attributed audit evidence in the caller's transaction."""
    complaint = await lock_case(session, complaint_id)
    if complaint is None:
        raise HTTPException(404, "Complaint not found")
    if complaint.case_version != change.expected_case_version:
        raise HTTPException(
            409,
            "The case changed since it was displayed. Reload the case before saving classification.",
        )
    if complaint.status in TERMINAL_STATUSES or complaint.legacy_approval_outcome_unknown:
        raise HTTPException(409, "A response has already been approved for this case.")
    approval = (
        await session.exec(
            select(ReviewEvent.id)
            .where(ReviewEvent.complaint_id == complaint_id, ReviewEvent.action == "approved")
            .limit(1)
        )
    ).first()
    if approval is not None:
        raise HTTPException(409, "A response has already been approved for this case.")

    latest = (
        await session.exec(
            select(Resolution.input_revision, ReviewEvent.action)
            .outerjoin(ReviewEvent, ReviewEvent.resolution_id == Resolution.id)
            .where(Resolution.complaint_id == complaint_id)
            .order_by(Resolution.version.desc())
            .limit(1)
        )
    ).first()
    awaiting_review = (
        latest is not None
        and latest.input_revision == complaint.input_revision
        and latest.action is None
    )
    if complaint.status == ComplaintStatus.draft_ready or awaiting_review:
        raise HTTPException(
            409,
            "A draft is awaiting review. Review the current draft before saving classification.",
        )

    advance_case(complaint, inputs_changed=True)
    complaint.status = ComplaintStatus.classified
    complaint.sentiment = change.sentiment
    complaint.intent = change.intent
    complaint.urgency = change.urgency
    complaint.priority_score = compute_priority_score(change.urgency, change.sentiment)
    complaint.classification_outcome = ClassificationState.manual
    complaint.classification_source = "manual"
    complaint.classification_stale = False
    complaint.classification_error = None
    complaint.classification_attempted_at = None
    complaint.classification_latency_ms = None
    complaint.classification_was_fallback = None
    complaint.classified_at = complaint.updated_at
    session.add(complaint)
    session.add(
        AuditLog(
            user_id=user_id,
            event="complaint_classified_manually",
            metadata_={
                "complaint_id": str(complaint_id),
                "case_version": complaint.case_version,
                "input_revision": complaint.input_revision,
                **change.model_dump(),
            },
        )
    )
    return complaint
