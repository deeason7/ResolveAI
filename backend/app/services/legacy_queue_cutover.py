"""Plan and apply one reviewed page of legacy queue reconciliation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, TypeAdapter, ValidationError, field_validator
from sqlalchemy import and_, tuple_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import load_only
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import ClassificationState, Complaint, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.models.resolution import Resolution
from app.models.review_event import ReviewEvent
from app.schemas.classification import ComplaintClassification
from app.services.case_transitions import TERMINAL_STATUSES
from app.services.jobs import enqueue_job, reserve_capacity
from app.services.legacy_queue_inventory import MAX_PAGE_SIZE, stream_id

MAX_FILE_BYTES = 1024 * 1024
PROPOSED = ("enqueue_versioned", "recover_current_state")


class StreamEntry(BaseModel):
    message_id: str
    complaint_id: uuid.UUID | None
    case_version: PositiveInt | None
    input_revision: PositiveInt | None
    has_feedback: bool
    payload_state: Literal[
        "valid", "unversioned", "invalid_complaint_id", "invalid_versions", "missing"
    ]

    @field_validator("message_id")
    @classmethod
    def validate_stream_id(cls, value: str) -> str:
        milliseconds, sequence = stream_id(value)
        return f"{milliseconds}-{sequence}"


class StreamPage(BaseModel):
    stream: str = Field(min_length=1, max_length=256)
    group: Literal["classifiers", "resolvers"]
    mode: Literal["unread", "pending"]
    stream_exists: bool
    group_exists: bool
    last_delivered_id: str | None
    next_after: str | None
    entries: list[StreamEntry] = Field(max_length=MAX_PAGE_SIZE)


class CaseEntry(BaseModel):
    complaint_id: uuid.UUID
    case_version: PositiveInt
    input_revision: PositiveInt
    expected_job_kind: Literal[JobKind.classification, JobKind.resolution]


class CasePage(BaseModel):
    next_after: uuid.UUID | None
    cases: list[CaseEntry] = Field(max_length=MAX_PAGE_SIZE)


Page = StreamPage | CasePage
Entry = StreamEntry | CaseEntry
PAGE_INPUT = TypeAdapter(Page)


class Decision(BaseModel):
    complaint_id: uuid.UUID | None
    kind: JobKind
    disposition: str
    message_id: str | None = None
    case_version: int | None = None
    input_revision: int | None = None
    job_id: uuid.UUID | None = None
    job_status: JobStatus | None = None
    review_event_id: uuid.UUID | None = None


class Plan(BaseModel):
    version: Literal[1] = 1
    target: str
    source: Page
    decisions: list[Decision] = Field(max_length=MAX_PAGE_SIZE)


def entries(page: Page) -> list[tuple[JobKind, Entry]]:
    if isinstance(page, CasePage):
        return [(entry.expected_job_kind, entry) for entry in page.cases]
    kind = JobKind.classification if page.group == "classifiers" else JobKind.resolution
    return [(kind, entry) for entry in page.entries]


def database_target(session: AsyncSession) -> str:
    url = session.get_bind().url
    overrides = {key: url.query.get(key) for key in ("host", "port", "database", "dbname")}
    identity = json.dumps([url.get_backend_name(), url.host, url.port, url.database, overrides])
    return hashlib.sha256(identity.encode()).hexdigest()


def classify_recovery(
    complaint: Complaint,
    kind: JobKind,
    entry: Entry,
    draft_id: uuid.UUID | None,
    draft_revision: int | None,
    review: ReviewEvent | None,
    has_approval: bool,
) -> str:
    if (
        complaint.status in TERMINAL_STATUSES
        or complaint.legacy_approval_outcome_unknown
        or has_approval
    ):
        return "protected_approval"
    if complaint.status in {ComplaintStatus.draft_ready, ComplaintStatus.needs_review}:
        return "protected_review"

    if isinstance(entry, StreamEntry) and entry.payload_state == "unversioned":
        if (complaint.case_version, complaint.input_revision) != (1, 1):
            return "ambiguous_unversioned"
    elif (complaint.case_version, complaint.input_revision) != (
        entry.case_version,
        entry.input_revision,
    ):
        return "stale_version"

    exact_rejection = (
        review is not None
        and review.action == "rejected"
        and review.case_version == complaint.case_version
        and review.input_revision == draft_revision == complaint.input_revision
        and kind == JobKind.resolution
        and complaint.status == ComplaintStatus.agent_triggered
    )
    if draft_id is not None and not exact_rejection:
        return "saved_draft_requires_review"
    if isinstance(entry, StreamEntry) and entry.has_feedback and not exact_rejection:
        return "ambiguous_feedback"

    if kind == JobKind.classification:
        if complaint.status != ComplaintStatus.pending:
            return "state_not_recoverable"
        if (
            complaint.classification_outcome
            not in {ClassificationState.pending, ClassificationState.legacy_unknown}
            or complaint.classification_source == "manual"
        ):
            return "classification_already_attempted"
        if isinstance(entry, CaseEntry) and complaint.cfpb_complaint_id is not None:
            return "historical_without_queue_evidence"
    else:
        if complaint.status not in {ComplaintStatus.escalated, ComplaintStatus.agent_triggered}:
            return "state_not_recoverable"
        if (
            complaint.classification_stale
            or complaint.classification_outcome == ClassificationState.unavailable
        ):
            return "classification_unusable"
        try:
            ComplaintClassification(
                sentiment=complaint.sentiment,
                intent=complaint.intent,
                urgency=complaint.urgency,
                reasoning="Validate the stored classification for queue recovery.",
            )
        except ValidationError:
            return "classification_unusable"

    if isinstance(entry, StreamEntry) and entry.payload_state == "valid":
        return "enqueue_versioned"
    return "recover_current_state"


async def inspect_page(session: AsyncSession, page: Page, *, lock: bool = False):
    """Evaluate a bounded page, optionally under the same locks as the eventual inserts."""
    source = entries(page)
    ids = {entry.complaint_id for _, entry in source if entry.complaint_id is not None}
    case_query = (
        select(Complaint)
        .where(Complaint.id.in_(ids))
        .order_by(Complaint.id)
        .options(
            load_only(
                Complaint.id,
                Complaint.status,
                Complaint.case_version,
                Complaint.input_revision,
                Complaint.legacy_approval_outcome_unknown,
                Complaint.cfpb_complaint_id,
                Complaint.classification_stale,
                Complaint.classification_outcome,
                Complaint.classification_source,
                Complaint.sentiment,
                Complaint.intent,
                Complaint.urgency,
            )
        )
        .execution_options(populate_existing=True)
    )
    if lock:
        case_query = case_query.with_for_update()
    cases = {case.id: case for case in (await session.exec(case_query)).all()}
    current_versions = [
        (case.id, case.case_version, case.input_revision) for case in cases.values()
    ]
    job_rows = (
        await session.exec(
            select(Job.complaint_id, Job.kind, Job.id, Job.status).where(
                tuple_(Job.complaint_id, Job.case_version, Job.input_revision).in_(current_versions)
            )
        )
    ).all()
    current_jobs = {(case_id, kind): (job_id, status) for case_id, kind, job_id, status in job_rows}
    newest_draft = (
        select(Resolution.id)
        .where(Resolution.complaint_id == Complaint.id)
        .order_by(Resolution.version.desc())
        .limit(1)
        .correlate(Complaint)
        .scalar_subquery()
    )
    draft_rows = (
        await session.exec(
            select(
                Complaint.id,
                Resolution.id,
                Resolution.input_revision,
                Resolution.draft_text,
                ReviewEvent,
            )
            .join(Resolution, Resolution.id == newest_draft)
            .outerjoin(
                ReviewEvent,
                and_(
                    ReviewEvent.resolution_id == Resolution.id,
                    ReviewEvent.complaint_id == Complaint.id,
                ),
            )
            .where(Complaint.id.in_(ids))
        )
    ).all()
    drafts = {}
    for case_id, draft_id, revision, draft_text, review in draft_rows:
        if (
            review is not None
            and review.draft_sha256 != hashlib.sha256(draft_text.encode()).hexdigest()
        ):
            review = None
        drafts[case_id] = (draft_id, revision, review)
    approved = set(
        (
            await session.exec(
                select(ReviewEvent.complaint_id)
                .where(ReviewEvent.complaint_id.in_(ids), ReviewEvent.action == "approved")
                .distinct()
            )
        ).all()
    )

    proposed = set()
    decisions = []
    for kind, entry in source:
        key = (entry.complaint_id, kind)
        case = cases.get(entry.complaint_id)
        draft_id, draft_revision, review = drafts.get(entry.complaint_id, (None, None, None))
        job_id, job_status = current_jobs.get(key, (None, None))
        if isinstance(entry, StreamEntry) and entry.payload_state not in {"valid", "unversioned"}:
            disposition = entry.payload_state
        elif case is None:
            disposition = "missing_case"
        else:
            disposition = classify_recovery(
                case, kind, entry, draft_id, draft_revision, review, case.id in approved
            )
            if disposition in PROPOSED:
                if job_id is not None:
                    disposition = "existing_job"
                elif key in proposed:
                    disposition = "duplicate_intent"
                else:
                    proposed.add(key)
        decisions.append(
            Decision(
                complaint_id=entry.complaint_id,
                kind=kind,
                disposition=disposition,
                message_id=entry.message_id if isinstance(entry, StreamEntry) else None,
                case_version=case.case_version if case else None,
                input_revision=case.input_revision if case else None,
                job_id=job_id,
                job_status=job_status,
                review_event_id=(
                    review.id if review and disposition in (*PROPOSED, "duplicate_intent") else None
                ),
            )
        )
    return decisions, cases, drafts


async def build_plan(session: AsyncSession, page: Page) -> Plan:
    decisions, _, _ = await inspect_page(session, page)
    return Plan(target=database_target(session), source=page, decisions=decisions)


def provenance(page: Page, decisions: list[Decision], selected: Decision) -> dict:
    if isinstance(page, CasePage):
        return {"origin": "database_case"}
    return {
        "origin": "redis_stream",
        "stream": page.stream,
        "group": page.group,
        "mode": page.mode,
        "message_ids": list(
            dict.fromkeys(
                item.message_id
                for item in decisions
                if (
                    item.complaint_id == selected.complaint_id
                    and item.kind == selected.kind
                    and item.disposition in (*PROPOSED, "duplicate_intent")
                )
            )
        ),
    }


async def apply_plan(
    session: AsyncSession, plan: Plan, *, max_pending: int, max_attempts: int
) -> list[Decision]:
    """Apply only reviewed candidates, atomically, with current case and job evidence."""
    if plan.target != database_target(session):
        raise ValueError("Plan was built for a different database target")
    await reserve_capacity(session, 0, max_pending=max_pending)
    current, cases, drafts = await inspect_page(session, plan.source, lock=True)
    selected = []
    results = []
    for reviewed, observed in zip(plan.decisions, current, strict=True):
        if reviewed.disposition not in PROPOSED:
            results.append(reviewed)
            continue
        if (
            (
                reviewed.complaint_id,
                reviewed.kind,
                reviewed.message_id,
                reviewed.case_version,
                reviewed.input_revision,
            )
            != (
                observed.complaint_id,
                observed.kind,
                observed.message_id,
                observed.case_version,
                observed.input_revision,
            )
            or observed.disposition not in (*PROPOSED, "existing_job")
            or (
                observed.disposition != "existing_job"
                and reviewed.review_event_id != observed.review_event_id
            )
        ):
            raise ValueError(
                f"Case {reviewed.complaint_id} changed since review. Generate a new plan."
            )
        results.append(observed)
        if observed.disposition in PROPOSED:
            selected.append((len(results) - 1, observed))
    await reserve_capacity(session, len(selected), max_pending=max_pending)
    for index, decision in selected:
        review = drafts.get(decision.complaint_id, (None, None, None))[2]
        payload = {"legacy_cutover": provenance(plan.source, plan.decisions, decision)}
        if decision.review_event_id is not None:
            payload["feedback"] = review.feedback
        job = await enqueue_job(
            session,
            cases[decision.complaint_id],
            decision.kind,
            payload=payload,
            requested_by=review.user_id if decision.review_event_id else None,
            review_event_id=decision.review_event_id,
            max_attempts=max_attempts,
        )
        results[index] = decision.model_copy(
            update={
                "disposition": "enqueued",
                "job_id": job.id,
                "job_status": job.status,
            }
        )
    return results


def summarize(decisions: list[Decision]) -> dict[str, int]:
    return dict(sorted(Counter(item.disposition for item in decisions).items()))


async def run(args: argparse.Namespace) -> dict:
    with args.file.open("rb") as source:
        data = source.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Inventory or plan exceeds the one-page file limit")
    page = PAGE_INPUT.validate_json(data) if args.command == "plan" else None
    if args.command == "apply":
        if hashlib.sha256(data).hexdigest() != args.sha256:
            raise ValueError("Plan digest does not match the reviewed file")
        plan = Plan.model_validate_json(data)

    from app.config import settings
    from app.database import AsyncSessionLocal, engine

    engine.echo = False
    async with AsyncSessionLocal() as session:
        if page is not None:
            plan = await build_plan(session, page)
            return {**plan.model_dump(mode="json"), "counts": summarize(plan.decisions)}
        decisions = await apply_plan(
            session,
            plan,
            max_pending=settings.job_max_pending,
            max_attempts=settings.job_max_attempts,
        )
        await session.commit()
        return {
            "decisions": [item.model_dump(mode="json") for item in decisions],
            "counts": summarize(decisions),
        }


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("file", type=Path, metavar="INVENTORY_PAGE.json")
    apply = commands.add_parser("apply")
    apply.add_argument("file", type=Path, metavar="PLAN.json")
    apply.add_argument("--sha256", required=True, help="SHA-256 of the reviewed plan file")
    args = parser.parse_args()
    try:
        report = asyncio.run(run(args))
    except (ValidationError, SQLAlchemyError, OSError) as exc:
        print(
            f"Cutover failed ({type(exc).__name__}). Check the inventory file and database target.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"Cutover failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
