"""
Complaint endpoints:

  GET    /complaints/             — paginated list with filters
  GET    /complaints/queue        — priority-sorted triage queue
  GET    /complaints/{id}         — fetch one
  GET    /complaints/{id}/similar — top-K nearest narratives (vector search)
  PATCH  /complaints/{id}/classification — save staff triage
  POST   /complaints/             — user submits a new complaint
  POST   /complaints/bulk-import  — admin-only CSV ingest (server-side path)

Listed and detail routes are authenticated (the dataset contains consumer
PII — even read access needs an account). Submitting needs a writer role
(analyst or admin) — a viewer is read-only. Bulk-import is admin-gated so even
an analyst can't trigger a 200K-row insert.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy import and_, func, or_
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.config import settings
from app.core.deps import get_current_user, require_admin, require_writer
from app.database import get_session
from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import JobKind
from app.models.user import User
from app.schemas.complaint import (
    BulkImportRequest,
    BulkImportResponse,
    ComplaintCreate,
    ComplaintFacets,
    ComplaintListResponse,
    ComplaintPublic,
    ComplaintQueueItem,
    ComplaintQueueResponse,
    ManualClassificationRequest,
    SimilarComplaintsResponse,
    SimilarityQuery,
    StaffQueueResponse,
    WorkView,
)
from app.services.classification_triage import save_manual_classification
from app.services.data_ingestion import InvalidImport, ingest_cfpb_csv
from app.services.job_requests import admit, fingerprint, replay, request_identity
from app.services.jobs import enqueue_job
from app.services.similarity import earlier_public_reports
from app.services.work_queue import staff_queue

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/complaints", tags=["complaints"])

# Sandbox bulk-import to mounted data dirs so an admin token can't
# accidentally (or intentionally) read /etc/passwd.
ALLOWED_IMPORT_ROOTS = (Path("/fine_tuning"), Path("/scripts"))


@router.get("/", response_model=ComplaintListResponse)
async def list_complaints(
    session: AsyncSession = Depends(get_session),
    _: User = Depends(get_current_user),
    status_: ComplaintStatus | None = Query(default=None, alias="status"),
    product: str | None = Query(default=None, max_length=255),
    company: str | None = Query(default=None, max_length=255),
    state: str | None = Query(default=None, min_length=2, max_length=2),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ComplaintListResponse:
    """Paginated complaint list with optional exact-match filters."""
    conditions = []
    if status_ is not None:
        conditions.append(Complaint.status == status_)
    if product is not None:
        conditions.append(Complaint.product == product)
    if company is not None:
        conditions.append(Complaint.company == company)
    if state is not None:
        conditions.append(Complaint.state == state.upper())

    count_stmt = select(func.count(Complaint.id))
    list_stmt = select(Complaint).order_by(Complaint.created_at.desc())
    for cond in conditions:
        count_stmt = count_stmt.where(cond)
        list_stmt = list_stmt.where(cond)

    total = (await session.exec(count_stmt)).one()
    rows = (await session.exec(list_stmt.offset(offset).limit(limit))).all()

    return ComplaintListResponse(
        items=[ComplaintPublic.model_validate(c) for c in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


# The queue handles pending cases separately using their classification outcome.
ACTIONABLE_STATUSES = (
    ComplaintStatus.classified,
    ComplaintStatus.escalated,
    ComplaintStatus.agent_triggered,
    ComplaintStatus.draft_ready,
    ComplaintStatus.needs_review,
)


# NOTE: declared before /{complaint_id} — route matching is declaration-order,
# and the path-param route would otherwise swallow "queue" as a (bad) UUID.
@router.get("/queue", response_model=StaffQueueResponse | ComplaintQueueResponse)
async def triage_queue(
    session: AsyncSession = Depends(get_session),
    user: User = Depends(get_current_user),
    work_view: WorkView | None = Query(default=None),
    status_: ComplaintStatus | None = Query(default=None, alias="status"),
    classification_outcome: ClassificationState | None = Query(default=None),
    sentiment: str | None = Query(default=None, max_length=50),
    urgency_min: int | None = Query(default=None, ge=1, le=5),
    urgency_max: int | None = Query(default=None, ge=1, le=5),
    product: str | None = Query(default=None, max_length=255),
    company: str | None = Query(default=None, max_length=255),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ComplaintQueueResponse | StaffQueueResponse:
    """Show complaints by descending priority and urgency, with unscored cases last.

    Staff can request a work view to separate cases by their next step.
    Omitting it preserves the general queue. Creation time and ID break ties.
    """
    if work_view is not None:
        require_writer(user)
    if urgency_min is not None and urgency_max is not None and urgency_min > urgency_max:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="urgency_min cannot exceed urgency_max",
        )

    conditions = []
    if classification_outcome is not None:
        conditions.append(Complaint.classification_outcome == classification_outcome)
    if status_ is not None:
        conditions.append(Complaint.status == status_)
    elif work_view is None:
        pending_outcome = (
            ClassificationState.pending
            if classification_outcome == ClassificationState.pending
            else ClassificationState.unavailable
        )
        actionable = [
            Complaint.status.in_(ACTIONABLE_STATUSES),
            and_(
                Complaint.status == ComplaintStatus.pending,
                Complaint.classification_outcome == pending_outcome,
            ),
        ]
        if classification_outcome is None:
            actionable.append(
                and_(
                    Complaint.status == ComplaintStatus.response_approved,
                    Complaint.closed_at.is_(None),
                    Complaint.legacy_approval_outcome_unknown.is_(False),
                )
            )
        conditions.append(or_(*actionable))
    if sentiment is not None:
        conditions.append(Complaint.sentiment == sentiment)
    if urgency_min is not None:
        conditions.append(Complaint.urgency >= urgency_min)
    if urgency_max is not None:
        conditions.append(Complaint.urgency <= urgency_max)
    if product is not None:
        conditions.append(Complaint.product == product)
    if company is not None:
        conditions.append(Complaint.company == company)

    if work_view is not None:
        return await staff_queue(session, work_view, conditions, limit=limit, offset=offset)

    count_stmt = select(func.count(Complaint.id))
    queue_stmt = select(Complaint).order_by(
        Complaint.priority_score.desc().nulls_last(),
        Complaint.urgency.desc().nulls_last(),
        Complaint.created_at.asc(),
        Complaint.id.asc(),
    )
    for cond in conditions:
        count_stmt = count_stmt.where(cond)
        queue_stmt = queue_stmt.where(cond)

    total = (await session.exec(count_stmt)).one()
    rows = (await session.exec(queue_stmt.offset(offset).limit(limit))).all()

    return ComplaintQueueResponse(
        items=[ComplaintQueueItem.from_complaint(c) for c in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/facets", response_model=ComplaintFacets)
async def complaint_facets(
    session: AsyncSession = Depends(get_session),
    _: User = Depends(get_current_user),
) -> ComplaintFacets:
    """Distinct product and company values, for the filter dropdowns.

    Declared before /{complaint_id} so "facets" isn't parsed as a UUID — same
    reason /queue sits up here. SELECT DISTINCT over the corpus; both lists are
    static between reseeds, so the frontend caches them.
    """
    products = (
        await session.exec(
            select(Complaint.product)
            .where(Complaint.product.is_not(None))
            .distinct()
            .order_by(Complaint.product)
        )
    ).all()
    companies = (
        await session.exec(
            select(Complaint.company)
            .where(Complaint.company.is_not(None))
            .distinct()
            .order_by(Complaint.company)
        )
    ).all()
    return ComplaintFacets(products=list(products), companies=list(companies))


@router.get("/{complaint_id}", response_model=ComplaintPublic)
async def get_complaint(
    complaint_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    _: User = Depends(get_current_user),
) -> ComplaintPublic:
    """Fetch a single complaint by UUID."""
    complaint = await session.get(Complaint, complaint_id)
    if complaint is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    return ComplaintPublic.model_validate(complaint)


@router.patch("/{complaint_id}/classification", response_model=ComplaintPublic)
async def classify_manually(
    complaint_id: uuid.UUID,
    body: ManualClassificationRequest,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(require_writer),
) -> ComplaintPublic:
    """Persist analyst triage for an exact case version."""
    complaint = await save_manual_classification(session, complaint_id, current_user.id, body)
    await session.commit()
    return ComplaintPublic.model_validate(complaint)


@router.get("/{complaint_id}/similar", response_model=SimilarComplaintsResponse)
async def similar_complaints(
    complaint_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
    _: User = Depends(get_current_user),
    product: str | None = Query(default=None, max_length=255),
    limit: int = Query(default=5, ge=1, le=10),
) -> SimilarComplaintsResponse:
    """Find earlier public reports by similarity. Empty results are valid."""
    complaint = await session.get(Complaint, complaint_id)
    if complaint is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    query = SimilarityQuery.for_case(complaint, product=product, limit=limit)
    # End the read transaction before CPU work or a network request.
    await session.commit()
    try:
        items = await earlier_public_reports(session, query)
    except Exception as exc:
        logger.warning("similarity search failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Similarity search is temporarily unavailable",
        ) from None
    return SimilarComplaintsResponse(items=items)


@router.post("/", response_model=ComplaintPublic, status_code=status.HTTP_201_CREATED)
async def submit_complaint(
    body: ComplaintCreate,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(require_writer),
    idempotency_key: str | None = Header(default=None, min_length=1, max_length=128),
) -> ComplaintPublic:
    """Persist a complaint and its classification job in one transaction."""
    await admit(session)
    key = request_identity(current_user.id, "complaints.submit", idempotency_key)
    request_fingerprint = fingerprint(body.model_dump())
    existing = await replay(session, key, request_fingerprint)
    if existing is not None:
        complaint = await session.get(Complaint, existing.complaint_id)
        return ComplaintPublic.model_validate(complaint)
    await admit(session, 1)
    complaint = Complaint(
        narrative=body.narrative,
        product=body.product,
        sub_product=body.sub_product,
        issue=body.issue,
        sub_issue=body.sub_issue,
        company=body.company,
        state=body.state.upper() if body.state else None,
    )
    session.add(complaint)
    await session.flush()
    await enqueue_job(
        session,
        complaint,
        JobKind.classification,
        idempotency_key=key,
        requested_by=current_user.id,
        request_fingerprint=request_fingerprint,
        max_attempts=settings.job_max_attempts,
    )
    await session.commit()
    logger.info("Complaint submitted: %s", complaint.id)
    return ComplaintPublic.model_validate(complaint)


@router.post(
    "/bulk-import",
    response_model=BulkImportResponse,
    status_code=status.HTTP_200_OK,
)
async def bulk_import(
    body: BulkImportRequest,
    _: User = Depends(require_admin),
) -> BulkImportResponse:
    """Ingest a server-local normalized CFPB CSV. Idempotent."""
    csv_path = Path(body.path).resolve()
    if not any(
        str(csv_path).startswith(str(root.resolve()) + "/") for root in ALLOWED_IMPORT_ROOTS
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"path must be under one of {[str(r) for r in ALLOWED_IMPORT_ROOTS]}",
        )
    if not csv_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CSV not found")

    try:
        result = await ingest_cfpb_csv(csv_path, batch_size=body.batch_size)
    except InvalidImport as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from None
    return BulkImportResponse.model_validate(result, from_attributes=True)
