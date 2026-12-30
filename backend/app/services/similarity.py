"""Rank with Qdrant and check the candidate records against PostgreSQL."""

import asyncio
from datetime import datetime, time
from uuid import UUID

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import Complaint
from app.schemas.complaint import SimilarComplaintItem, SimilarityQuery
from app.services.embedder import embed_text
from app.services.vector_store import VectorStore, get_default_store

# Provisional MiniLM cutoff from a small synthetic comparison. See docs/architecture.md.
MIN_SIMILARITY = 0.65
CANDIDATE_LIMIT = 51


async def earlier_public_reports(
    session: AsyncSession,
    query: SimilarityQuery,
    *,
    vector_store: VectorStore | None = None,
) -> list[SimilarComplaintItem]:
    """Return up to the requested limit from one bounded page, in rank order."""
    if query.before is None or not query.narrative.strip():
        return []
    store = vector_store or await asyncio.to_thread(get_default_store)
    vector = await asyncio.to_thread(embed_text, query.narrative)
    filters = {"product": query.product} if query.product else None
    hits = await asyncio.to_thread(store.search_similar, vector, filters, CANDIDATE_LIMIT)

    candidates = {}
    for hit in hits[:CANDIDATE_LIMIT]:
        try:
            key = UUID(hit.complaint_id)
        except (ValueError, TypeError, AttributeError):
            continue
        if key == query.complaint_id or not MIN_SIMILARITY <= hit.score <= 1.000001:
            continue
        candidates.setdefault(key, hit)
    if not candidates:
        return []

    statement = select(Complaint).where(
        Complaint.id.in_(candidates.keys()),
        Complaint.cfpb_complaint_id.is_not(None),
        Complaint.date_received < datetime.combine(query.before, time.min),
    )
    if query.product:
        statement = statement.where(Complaint.product == query.product)
    if query.issue:
        statement = statement.where(Complaint.issue == query.issue)
    rows = {row.id: row for row in (await session.exec(statement)).all()}

    items = []
    for key, hit in candidates.items():
        row = rows.get(key)
        if not row or not row.cfpb_complaint_id.strip() or not row.narrative.strip():
            continue
        # Legacy points lack a revision. Never reuse them for edited inputs.
        if "input_revision" in hit.payload:
            revision = hit.payload["input_revision"]
            if type(revision) is not int or revision != row.input_revision:
                continue
        elif row.input_revision != 1:
            continue
        items.append(SimilarComplaintItem.from_hit(row, min(hit.score, 1.0)))
        if len(items) == query.limit:
            break
    return items
