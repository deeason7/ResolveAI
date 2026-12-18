"""Record simulated delivery and closure of an approved response."""

import uuid

from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.audit_log import AuditLog
from app.models.complaint import Complaint
from app.schemas.case_outcome import CaseClosureRequest, CaseDeliveryRequest
from app.services.case_transitions import advance_case, conflict
from app.services.resolution_export import approved_response_metadata, lock_approved_response


async def record_case_outcome(
    session: AsyncSession,
    complaint_id: uuid.UUID,
    actor_id: uuid.UUID,
    request: CaseDeliveryRequest | CaseClosureRequest,
) -> Complaint:
    complaint, resolution, approval, _ = await lock_approved_response(
        session, complaint_id, request
    )
    if complaint.closed_at is not None:
        raise conflict("This case is already closed")

    closing = isinstance(request, CaseClosureRequest)
    if closing and complaint.response_delivered_at is None:
        raise conflict("Record simulated delivery before closing the case")
    if not closing and complaint.response_delivered_at is not None:
        raise conflict("Simulated delivery has already been recorded")

    advance_case(complaint)
    if closing:
        complaint.closed_at = max(complaint.updated_at, complaint.response_delivered_at)
        complaint.outcome = request.outcome
        event = "case_closed"
        evidence = {"closed_at": complaint.closed_at.isoformat(), "outcome": request.outcome.value}
    else:
        complaint.response_delivered_at = complaint.updated_at
        event = "case_delivery_simulated"
        evidence = {"response_delivered_at": complaint.response_delivered_at.isoformat()}

    session.add(complaint)
    session.add(
        AuditLog(
            user_id=actor_id,
            event=event,
            metadata_={
                **approved_response_metadata(complaint, resolution, approval),
                **evidence,
                "reason": request.reason,
            },
        )
    )
    return complaint
