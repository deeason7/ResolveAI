"""Canonical Qdrant metadata for the same complaint input revision."""

from typing import Any

from sqlmodel import select

from app.models.complaint import Complaint
from app.models.job import Job, JobKind

NARRATIVE_PREVIEW_LEN = 200


def vector_input_query():
    """Fetch one matching payload per case in the same statement as its snapshot.

    A later review may advance the case version without changing classification
    inputs. Retain the latest index job for those inputs across review transitions.
    """
    latest = (
        select(Job.payload)
        .where(
            Job.kind == JobKind.index,
            Job.complaint_id == Complaint.id,
            Job.input_revision == Complaint.input_revision,
        )
        .order_by(Job.case_version.desc())
        .limit(1)
        .correlate(Complaint)
        .scalar_subquery()
    )
    return select(Complaint, latest.label("index_payload"))


def vector_payload(case: Complaint, index_payload: dict | None) -> dict[str, Any]:
    payload = {
        "product": case.product,
        "issue": case.issue,
        "company": case.company,
        "company_response": case.company_response,
        "state": case.state,
        "sentiment": case.sentiment,
        "intent": case.intent,
        "urgency": case.urgency,
        "input_revision": case.input_revision,
        "key_entities": (index_payload or {}).get("key_entities", []),
    }
    # Only public imports may include a verbatim excerpt in the external index.
    if (case.cfpb_complaint_id or "").strip():
        preview = case.narrative[:NARRATIVE_PREVIEW_LEN]
        if len(case.narrative) > NARRATIVE_PREVIEW_LEN:
            preview += "…"
        payload["narrative_preview"] = preview
    return payload
