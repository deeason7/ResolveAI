"""Check the correlated JSON projection with the real PostgreSQL driver."""

import pytest

from app.models.complaint import Complaint
from app.models.job import JobKind
from app.services.jobs import enqueue_job
from app.services.vector_payload import vector_input_query, vector_payload


@pytest.mark.postgres
async def test_stream_current_metadata_after_review(pg_sessionmaker):
    async with pg_sessionmaker() as session:
        current = Complaint(narrative="Synthetic public record", cfpb_complaint_id="123")
        stale = Complaint(narrative="Private submission")
        session.add_all([current, stale])
        for case in (current, stale):
            await enqueue_job(session, case, JobKind.index, payload={"key_entities": ["old"]})
            case.input_revision += 1
            case.case_version += 1
        await enqueue_job(session, current, JobKind.index, payload={"key_entities": ["bank"]})
        current.case_version += 1
        await session.commit()
        result = await session.stream(vector_input_query().execution_options(yield_per=1))
        rows = {case.id: vector_payload(case, data) async for case, data in result}
        assert rows[current.id]["key_entities"] == ["bank"]
        assert rows[current.id]["narrative_preview"] == current.narrative
        assert rows[stale.id]["key_entities"] == []
        assert "narrative_preview" not in rows[stale.id]


@pytest.mark.postgres
async def test_bounded_ranking_rechecks_eligibility_in_postgres(pg_sessionmaker, monkeypatch):
    from datetime import datetime
    from uuid import uuid4

    from app.schemas.complaint import SimilarityQuery
    from app.services import similarity
    from app.services.agent.tools import search_public_reports
    from app.services.vector_store import SimilarComplaint

    def report(number, **fields):
        return Complaint(
            **{
                "cfpb_complaint_id": str(number),
                "narrative": f"Canonical report {number}",
                "date_received": datetime(2024, 1, 1),
                "product": "Card",
                "issue": "Payment",
                **fields,
            }
        )

    origin = report(1, date_received=datetime(2024, 1, 3), created_at=datetime(2024, 1, 2, 12))
    prior = report(2)
    revised = report(3, input_revision=2)
    excluded = [
        report(4, date_received=datetime(2024, 1, 2)),
        report(5, date_received=None),
        report(6, cfpb_complaint_id=None),
        report(7, issue="Other"),
        report(8, product="Other"),
        report(9, narrative="  "),
        report(10, input_revision=2),
        report(11, input_revision=2),
        report(12),
        report(13),
        report(14),
        report(15),
        report(16),
        report(17),
    ]
    async with pg_sessionmaker() as session:
        session.add_all([origin, prior, revised, *excluded])
        await session.commit()

    query = SimilarityQuery.for_case(origin, product=origin.product, issue=origin.issue)
    assert query.before == origin.created_at.date()

    def hit(row, score=0.92, **payload):
        return SimilarComplaint(
            str(row.id), score, {"narrative_preview": "Untrusted text", **payload}
        )

    staged = [
        hit(origin),
        SimilarComplaint("bad-id", 0.99, {}),
        SimilarComplaint(str(uuid4()), 0.98, {}),
        *(hit(row) for row in excluded[:7]),
        hit(excluded[7], input_revision=1),
        hit(excluded[8], input_revision=True),
        hit(excluded[9], input_revision=None),
        hit(excluded[10], score=float("nan")),
        hit(excluded[11], score=1.5),
        hit(excluded[12], score=0.64999),
        hit(revised, 0.83, input_revision=2),
        hit(revised, 0.80, input_revision=2),
        hit(prior, 0.65),
    ]
    staged.extend([hit(origin)] * (51 - len(staged)))
    staged.append(hit(excluded[-1]))

    class RankedCandidates:
        def search_similar(self, vector, filters, limit):
            assert filters == {"product": "Card"} and limit == 51
            return staged

    monkeypatch.setattr(similarity, "embed_text", lambda text: [0.1] * 384)
    store = RankedCandidates()
    async with pg_sessionmaker() as session:
        results = await similarity.earlier_public_reports(session, query, vector_store=store)
    agent = await search_public_reports(query, session_factory=pg_sessionmaker, vector_store=store)
    assert [row.id for row in results] == [revised.id, prior.id]
    assert [row.complaint_id for row in agent] == [str(row.id) for row in results]
    assert [row.narrative_preview for row in agent] == [revised.narrative, prior.narrative]
    assert [row.similarity_score for row in agent] == [0.83, 0.65]
