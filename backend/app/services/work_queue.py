"""Explain staff work using the current case, latest draft and matching jobs."""

from typing import NamedTuple

from sqlalchemy import DateTime, and_, case, func, literal, or_, true
from sqlalchemy.orm import aliased
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.models.resolution import GuardrailStatus, Resolution
from app.models.review_event import ReviewEvent
from app.schemas.complaint import ComplaintQueueItem, StaffQueueItem, StaffQueueResponse, WorkView


class Guidance(NamedTuple):
    view: WorkView
    reason: str
    action: str


# Both pagination and the displayed explanation use this mapping.
GUIDANCE = {
    "unconfirmed": Guidance(
        WorkView.blocked, "Source unconfirmed", "Verify the source before triage"
    ),
    "triage": Guidance(WorkView.ready, "Priority needed", "Set priority and labels"),
    "draft": Guidance(WorkView.ready, "Triage complete", "Prepare a response"),
    "review": Guidance(WorkView.ready, "Saved response", "Review the latest text"),
    "deliver": Guidance(WorkView.ready, "Response approved", "Record simulated delivery"),
    "close": Guidance(WorkView.ready, "Delivery recorded", "Record the outcome"),
    "stale": Guidance(WorkView.blocked, "Case inputs changed", "Save a new revision"),
    "labels": Guidance(WorkView.blocked, "Classification unavailable", "Triage manually"),
    "classification_failed": Guidance(WorkView.blocked, "Classification failed", "Triage manually"),
    "draft_failed": Guidance(WorkView.blocked, "Drafting failed", "Write a response manually"),
    "checks": Guidance(
        WorkView.blocked, "Draft checks incomplete or failed", "Inspect checks and revise"
    ),
    "rejected": Guidance(WorkView.blocked, "Response rejected", "Write a new revision"),
    "missing": Guidance(WorkView.blocked, "No current draft or job", "Write a response manually"),
    "verify": Guidance(
        WorkView.blocked, "Review history inconsistent", "Check the recorded decision"
    ),
    "expired": Guidance(
        WorkView.blocked, "Worker lease expired", "Check the job or continue manually"
    ),
    "classifying": Guidance(
        WorkView.processing, "Classification queued or running", "Refresh or triage manually"
    ),
    "drafting": Guidance(
        WorkView.processing, "Draft queued or running", "Refresh or write manually"
    ),
    "closed": Guidance(WorkView.completed, "Case closed", "View the recorded outcome"),
    "legacy": Guidance(WorkView.history, "Legacy outcome unknown", "Inspect case history"),
    "public": Guidance(WorkView.public, "Public report", "Read for context"),
}


def _current_job(job, kind: JobKind):
    # The intent constraint allows one job for this kind and exact pair of versions.
    return and_(
        job.complaint_id == Complaint.id,
        job.kind == kind,
        job.case_version == Complaint.case_version,
        job.input_revision == Complaint.input_revision,
    )


# Earlier imports could omit their identifier. A blank key is not proof of origin.
_SOURCE_ID = func.nullif(func.trim(Complaint.cfpb_complaint_id, " \t\n\r\v\f"), "")


def _case_states(conditions, now):
    classification = aliased(Job)
    drafting = aliased(Job)
    latest = (
        select(Resolution.id)
        .where(Resolution.complaint_id == Complaint.id)
        .order_by(Resolution.version.desc())
        .limit(1)
        .correlate(Complaint)
        .scalar_subquery()
    )
    active = (JobStatus.queued, JobStatus.running)
    approval = and_(
        ReviewEvent.action == "approved",
        ReviewEvent.complaint_id == Complaint.id,
        ReviewEvent.case_version <= Complaint.case_version,
        ReviewEvent.input_revision == Complaint.input_revision,
        Resolution.input_revision == Complaint.input_revision,
        Complaint.status == ComplaintStatus.response_approved,
    )
    state = case(
        (
            or_(
                Complaint.legacy_approval_outcome_unknown,
                Complaint.status == ComplaintStatus.resolved,
            ),
            "legacy",
        ),
        (Complaint.closed_at.is_not(None), "closed"),
        (and_(approval, Complaint.response_delivered_at.is_not(None)), "close"),
        (approval, "deliver"),
        (
            or_(
                Complaint.status == ComplaintStatus.response_approved,
                ReviewEvent.action == "approved",
            ),
            "verify",
        ),
        (or_(classification.lease_expires_at <= now, drafting.lease_expires_at <= now), "expired"),
        (classification.status.in_(active), "classifying"),
        (drafting.status.in_(active), "drafting"),
        (classification.status == JobStatus.failed, "classification_failed"),
        (drafting.status == JobStatus.failed, "draft_failed"),
        (
            and_(
                classification.id.is_(None),
                drafting.id.is_(None),
                Resolution.id.is_(None),
                Complaint.classification_outcome.in_(
                    (ClassificationState.pending, ClassificationState.legacy_unknown)
                ),
            ),
            "unconfirmed",
        ),
        (Resolution.input_revision != Complaint.input_revision, "stale"),
        (ReviewEvent.action == "rejected", "rejected"),
        (
            and_(
                Resolution.author_id.is_(None),
                Resolution.guardrail_status != GuardrailStatus.passed,
            ),
            "checks",
        ),
        (
            and_(
                Resolution.id.is_not(None),
                Complaint.status.in_((ComplaintStatus.draft_ready, ComplaintStatus.needs_review)),
            ),
            "review",
        ),
        (
            or_(
                Complaint.classification_stale,
                Complaint.classification_outcome == ClassificationState.unavailable,
            ),
            "labels",
        ),
        (
            Complaint.status.in_((ComplaintStatus.draft_ready, ComplaintStatus.agent_triggered)),
            "missing",
        ),
        (
            or_(
                Complaint.status == ComplaintStatus.pending,
                Complaint.urgency.is_(None),
                Complaint.classification_outcome == ClassificationState.pending,
            ),
            "triage",
        ),
        else_="draft",
    )
    return (
        select(Complaint.id, state.label("reason"))
        .outerjoin(classification, _current_job(classification, JobKind.classification))
        .outerjoin(drafting, _current_job(drafting, JobKind.resolution))
        .outerjoin(Resolution, Resolution.id == latest)
        .outerjoin(ReviewEvent, ReviewEvent.resolution_id == Resolution.id)
        .where(_SOURCE_ID.is_(None), *conditions)
    )


async def staff_queue(
    session: AsyncSession, view: WorkView, conditions: list, *, limit: int, offset: int
) -> StaffQueueResponse:
    """Use one statement for filtered counts and rows, including out-of-range pages."""
    # Public imports never need joins to jobs, drafts or review events.
    if view == WorkView.public:
        states = select(Complaint.id, literal("public").label("reason")).where(
            _SOURCE_ID.is_not(None), *conditions
        )
        views = [WorkView.public]
    else:
        # Leases use the database clock. Compare every row to the same statement time.
        now = (
            func.timezone("UTC", func.statement_timestamp())
            if session.get_bind().dialect.name == "postgresql"
            else func.strftime("%Y-%m-%d %H:%M:%f000", "now", type_=DateTime())
        )
        states = _case_states(conditions, now)
        views = [item for item in WorkView if item != WorkView.public]
    states = states.cte("states")
    reasons = {
        section: [code for code, hint in GUIDANCE.items() if hint.view == section]
        for section in views
    }
    totals = select(
        *(
            func.count().filter(states.c.reason.in_(codes)).label(section.value)
            for section, codes in reasons.items()
        )
    ).cte("totals")
    order = (
        Complaint.priority_score.desc().nulls_last(),
        Complaint.urgency.desc().nulls_last(),
        Complaint.created_at,
        Complaint.id,
    )
    page = (
        select(states.c.id, states.c.reason)
        .join(Complaint, Complaint.id == states.c.id)
        .where(states.c.reason.in_(reasons[view]))
        .order_by(*order)
        .offset(offset)
        .limit(limit)
        .cte("page")
    )
    query = (
        select(Complaint, page.c.reason, *totals.c)
        .select_from(totals)
        .outerjoin(page, true())
        .outerjoin(Complaint, Complaint.id == page.c.id)
        .order_by(*order)
    )
    rows = (await session.exec(query)).all()
    counts = dict(zip(views, rows[0][2:], strict=True))
    items = []
    for complaint, reason, *_ in rows:
        if complaint is None:
            continue
        guidance = GUIDANCE[reason]
        items.append(
            StaffQueueItem(
                **ComplaintQueueItem.from_complaint(complaint).model_dump(),
                work_reason=guidance.reason,
                next_action=guidance.action,
            )
        )
    return StaffQueueResponse(
        work_view=view, counts=counts, items=items, total=counts[view], limit=limit, offset=offset
    )
