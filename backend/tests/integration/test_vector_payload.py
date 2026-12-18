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
