"""Verify approved response identity and prepare its audited export."""

import hashlib
import uuid

from fastapi import HTTPException
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.audit_log import AuditLog
from app.models.complaint import Complaint, ComplaintStatus
from app.models.resolution import Resolution
from app.models.review_event import ReviewEvent
from app.schemas.resolution import ResolutionExportRequest
from app.services.case_transitions import conflict, lock_case


async def lock_approved_response(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    request: ResolutionExportRequest,
) -> tuple[Complaint, Resolution, ReviewEvent, bytes]:
    complaint = await lock_case(session, complaint_id)
    if complaint is None:
        raise HTTPException(404, "Complaint not found")
    if complaint.case_version != request.expected_case_version:
        raise conflict("The case changed since the response was displayed")
    if (
        complaint.status != ComplaintStatus.response_approved
        or complaint.legacy_approval_outcome_unknown
    ):
        raise conflict("This case has no recorded approval for the selected response")

    resolution = await session.get(Resolution, request.resolution_id)
    if resolution is None or resolution.complaint_id != complaint_id:
        raise conflict("The selected response does not belong to this case")
    approval = (
        await session.exec(
            select(ReviewEvent).where(
                ReviewEvent.complaint_id == complaint_id,
                ReviewEvent.resolution_id == resolution.id,
                ReviewEvent.action == "approved",
                ReviewEvent.case_version <= complaint.case_version,
                ReviewEvent.input_revision == resolution.input_revision,
            )
        )
    ).one_or_none()
    if approval is None:
        raise conflict("The selected response has no matching approval")

    content = resolution.draft_text.encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    if resolution.input_revision != complaint.input_revision or digest != approval.draft_sha256:
        raise conflict("The saved response no longer matches the approval record")
    return complaint, resolution, approval, content


def approved_response_metadata(
    complaint: Complaint, resolution: Resolution, approval: ReviewEvent
) -> dict:
    return {
        "complaint_id": str(complaint.id),
        "resolution_id": str(resolution.id),
        "version": resolution.version,
        "case_version": complaint.case_version,
        "input_revision": resolution.input_revision,
        "review_event_id": str(approval.id),
        "draft_sha256": approval.draft_sha256,
    }


async def prepare_approved_export(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    actor_id: uuid.UUID,
    request: ResolutionExportRequest,
) -> tuple[bytes, str]:
    complaint, resolution, approval, content = await lock_approved_response(
        session, complaint_id, request
    )
    metadata = approved_response_metadata(complaint, resolution, approval)
    if resolution.guardrail_checks is not None:
        # Preserve the evidence separately. The text download stays byte-identical.
        metadata["sources"] = resolution.guardrail_checks.get("sources", [])
    session.add(
        AuditLog(
            user_id=actor_id,
            event="resolution_exported",
            metadata_=metadata,
        )
    )
    return content, f"response-v{resolution.version}.txt"
