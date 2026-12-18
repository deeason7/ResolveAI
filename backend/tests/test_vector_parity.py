"""Backfill and worker writes must be interchangeable for a fixed input revision."""

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import event

from app.models.complaint import Complaint
from app.models.job import JobKind
from app.services.jobs import enqueue_job
from app.services.vector_store import VectorStore
from app.workers.index_worker import IndexWorker
from tests.test_classification_worker import factory as factory

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "populate_vector_db.py"
spec = importlib.util.spec_from_file_location("populate_vector_db", SCRIPT)
backfill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backfill)


@pytest.mark.parametrize("public", [True, False])
async def test_interleaved_writes_preserve_payload_and_preview_boundary(
    factory, monkeypatch, public
):
    async with factory() as session:
        case = Complaint(
            narrative="x" * 201,
            cfpb_complaint_id="10001" if public else None,
            company_response="Closed with explanation" if public else None,
            company="Synthetic Bank",
            product="Cards",
            state="CA",
            issue="Fees",
            intent="dispute_resolution",
            urgency=3,
            sentiment="negative",
        )
        session.add(case)
        await enqueue_job(session, case, JobKind.index, payload={"key_entities": ["old"]})
        case.input_revision += 1
        case.case_version += 1
        await enqueue_job(session, case, JobKind.index, payload={"key_entities": ["earlier"]})
        case.case_version += 1
        await enqueue_job(session, case, JobKind.index, payload={"key_entities": ["current"]})
        case.case_version += 1
        await session.commit()

    qdrant = QdrantClient(location=":memory:")
    store = VectorStore(qdrant, dim=2)
    store.ensure_collection()
    monkeypatch.setattr(backfill, "get_default_store", lambda: store)
    monkeypatch.setattr(backfill, "AsyncSessionLocal", factory)
    monkeypatch.setattr(backfill, "embed_batch", lambda *args: [[0.1, 0.2]])
    monkeypatch.setattr("app.workers.index_worker.embed_text", lambda _: [0.1, 0.2])
    worker = IndexWorker(store, AsyncMock(), session_factory=factory)

    expected = {
        "product": "Cards",
        "issue": "Fees",
        "company": "Synthetic Bank",
        "company_response": case.company_response,
        "state": "CA",
        "sentiment": "negative",
        "intent": "dispute_resolution",
        "urgency": 3,
        "input_revision": 2,
        "key_entities": ["current"],
    }
    if public:
        expected["narrative_preview"] = "x" * 200 + "…"

    def verify():
        assert store.collection_count() == 1
        assert qdrant.retrieve(store.collection_name, [str(case.id)])[0].payload == expected

    try:
        await backfill.populate(1, None)
        verify()
        for _ in range(3):
            assert await worker.run_once()
            verify()
        assert not await worker.run_once()
        await backfill.populate(1, None)
        verify()
    finally:
        qdrant.close()


async def test_backfill_streams_one_query_without_stale_entity_fallback(factory, monkeypatch):
    async with factory() as session:
        first = Complaint(narrative="Synthetic complaint", cfpb_complaint_id=" ")
        second = Complaint(narrative="New intake")
        session.add_all([first, second])
        await enqueue_job(session, first, JobKind.index, payload={"key_entities": ["stale"]})
        first.case_version += 1
        first.input_revision += 1
        await enqueue_job(session, first, JobKind.resolution, payload={"key_entities": ["wrong"]})
        await session.commit()
        engine = session.bind.sync_engine

    qdrant = QdrantClient(location=":memory:")
    store = VectorStore(qdrant, dim=2)
    store.ensure_collection()
    monkeypatch.setattr(backfill, "get_default_store", lambda: store)
    monkeypatch.setattr(backfill, "AsyncSessionLocal", factory)
    monkeypatch.setattr(backfill, "embed_batch", lambda *args: [[0.1, 0.2]])
    statements = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        await backfill.populate(1, None)
        assert len(statements) == 1
        assert store.collection_count() == 2
        for case in (first, second):
            payload = qdrant.retrieve(store.collection_name, [str(case.id)])[0].payload
            assert payload["input_revision"] == case.input_revision
            assert payload["key_entities"] == []
            assert "narrative_preview" not in payload
    finally:
        event.remove(engine, "before_cursor_execute", record)
        qdrant.close()
