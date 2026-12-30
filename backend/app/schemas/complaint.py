"""Complaint request and response contracts.

Queue rows expose a preview and the recorded priority. Staff responses also
describe the work state without including job payloads or draft text.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.complaint import CaseOutcome, ClassificationState, Complaint, ComplaintStatus
from app.schemas.classification import Intent, Sentiment


class ComplaintCreate(BaseModel):
    """Body for POST /complaints/ — user-submitted complaint."""

    narrative: str = Field(min_length=10, max_length=20_000)
    product: str | None = Field(default=None, max_length=255)
    sub_product: str | None = Field(default=None, max_length=255)
    issue: str | None = Field(default=None, max_length=255)
    sub_issue: str | None = Field(default=None, max_length=255)
    company: str | None = Field(default=None, max_length=255)
    state: str | None = Field(default=None, min_length=2, max_length=2)


class ManualClassificationRequest(BaseModel):
    """Staff labels for the case version displayed to the reviewer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    expected_case_version: int = Field(strict=True, ge=1)
    sentiment: Sentiment
    intent: Intent
    urgency: int = Field(strict=True, ge=1, le=5)
    reason: str = Field(min_length=1, max_length=500)


class ClassificationMetadata(BaseModel):
    case_version: int
    input_revision: int
    legacy_approval_outcome_unknown: bool
    classification_outcome: ClassificationState
    classification_source: str | None
    classification_stale: bool
    classification_attempted_at: datetime | None
    classified_at: datetime | None
    classification_error: str | None
    classification_latency_ms: int | None
    classification_was_fallback: bool | None


class ComplaintMetadata(ClassificationMetadata):
    response_delivered_at: datetime | None = None
    closed_at: datetime | None = None
    outcome: CaseOutcome | None = None


class ComplaintPublic(ComplaintMetadata):
    """Full complaint as returned by GET /complaints/{id} and POST /complaints/."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    cfpb_complaint_id: str | None
    narrative: str
    product: str | None
    sub_product: str | None
    issue: str | None
    sub_issue: str | None
    company: str | None
    company_response: str | None
    state: str | None
    date_received: datetime | None
    status: ComplaintStatus
    sentiment: str | None
    intent: str | None
    urgency: int | None
    priority_score: float | None
    created_at: datetime
    updated_at: datetime


class ComplaintListResponse(BaseModel):
    """Paginated list of complaints."""

    items: list[ComplaintPublic]
    total: int
    limit: int
    offset: int


QUEUE_PREVIEW_CHARS = 200


class ComplaintQueueItem(ComplaintMetadata):
    """Lean triage-queue row.

    The queue is a table view — shipping each row's full narrative (up to
    20K chars) just to render 50 table rows wastes most of the payload, so
    this carries a preview and the detail page fetches the rest by id.
    """

    id: uuid.UUID
    company: str | None
    product: str | None
    issue: str | None
    state: str | None
    status: ComplaintStatus
    sentiment: str | None
    intent: str | None
    urgency: int | None
    priority_score: float | None
    narrative_preview: str
    date_received: datetime | None
    created_at: datetime

    @classmethod
    def from_complaint(cls, complaint: Complaint) -> ComplaintQueueItem:
        return cls(
            id=complaint.id,
            company=complaint.company,
            product=complaint.product,
            issue=complaint.issue,
            state=complaint.state,
            status=complaint.status,
            sentiment=complaint.sentiment,
            intent=complaint.intent,
            urgency=complaint.urgency,
            priority_score=complaint.priority_score,
            narrative_preview=complaint.narrative[:QUEUE_PREVIEW_CHARS],
            date_received=complaint.date_received,
            created_at=complaint.created_at,
            **{name: getattr(complaint, name) for name in ComplaintMetadata.model_fields},
        )


class ComplaintQueueResponse(BaseModel):
    """Priority-ordered triage queue page."""

    items: list[ComplaintQueueItem]
    total: int
    limit: int
    offset: int


class WorkView(str, Enum):
    ready = "ready"
    blocked = "blocked"
    processing = "processing"
    completed = "completed"
    history = "history"
    public = "public"


class StaffQueueItem(ComplaintQueueItem):
    work_reason: str
    next_action: str


class StaffQueueResponse(BaseModel):
    work_view: WorkView
    counts: dict[WorkView, int]
    items: list[StaffQueueItem]
    total: int
    limit: int
    offset: int


class SimilarityQuery(BaseModel):
    """The case identity and date boundary come from the server's case snapshot."""

    complaint_id: uuid.UUID
    narrative: str
    before: date | None
    issue: str | None = None
    product: str | None = None
    limit: int = Field(default=5, ge=1, le=10)

    @classmethod
    def for_case(
        cls,
        case: Complaint,
        *,
        product: str | None = None,
        issue: str | None = None,
        limit: int = 5,
    ) -> SimilarityQuery:
        # Import dates have day precision. An undated import has no safe cutoff.
        received = case.date_received
        if received is None and case.cfpb_complaint_id is None:
            received = case.created_at
        return cls(
            complaint_id=case.id,
            narrative=case.narrative,
            before=min(received.date(), case.created_at.date()) if received else None,
            product=product,
            issue=issue,
            limit=limit,
        )


class SimilarComplaintItem(ComplaintQueueItem):
    """A public report from an earlier day. A response category proves no outcome."""

    similarity_score: float
    company_response: str | None

    @classmethod
    def from_hit(cls, complaint: Complaint, score: float) -> SimilarComplaintItem:
        base = ComplaintQueueItem.from_complaint(complaint)
        return cls(
            **base.model_dump(),
            similarity_score=score,
            company_response=complaint.company_response,
        )


class SimilarComplaintsResponse(BaseModel):
    """Top-K similarity hits. No total/offset — K-nearest search doesn't paginate."""

    scope: Literal["earlier_public"] = "earlier_public"
    items: list[SimilarComplaintItem]


class BulkImportRequest(BaseModel):
    """Body for POST /complaints/bulk-import (admin only)."""

    path: str = Field(description="Server-local CSV path (must be under /fine_tuning/data/)")
    batch_size: int = Field(default=10_000, ge=100, le=50_000)


class BulkImportResponse(BaseModel):
    """Result counts from a bulk-import run."""

    rows_read: int
    rows_inserted: int
    rows_skipped: int
    duplicates: int
    missing_ids: int
    missing_narratives: int
    invalid_rows: int
    malformed_dates: int
    batches: int
    elapsed_seconds: float


class ComplaintFacets(BaseModel):
    """Distinct filter values for the triage/list dropdowns.

    Exact-match filters are unusable when you can't recall the precise string
    ("EQUIFAX, INC." vs "Equifax"), so the frontend turns these into selectable
    lists instead of free text. Both are static between reseeds — the frontend
    caches the response.
    """

    products: list[str]
    companies: list[str]
