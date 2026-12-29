"""Backfill and worker writes must be interchangeable for a fixed input revision."""

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sqlalchemy import event

from app.config import Settings, settings
from app.models.complaint import Complaint
from app.models.job import JobKind
from app.services import vector_store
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


REPLACEMENT = "complaint_embeddings_v2"


@pytest.fixture
def cluster(monkeypatch):
    """Share one in-memory server between a serving client and a build client."""
    server = QdrantClient(":memory:")
    client = Mock(wraps=server)
    client.close = Mock()
    client.retrieve = server.retrieve
    # In-memory Qdrant does not implement payload indexes.
    client.create_payload_index = Mock(
        return_value=qm.UpdateResult(status=qm.UpdateStatus.COMPLETED)
    )
    monkeypatch.setattr(vector_store, "_configured_client", lambda: client)
    vector_store.reset_default_store()
    try:
        yield client
    finally:
        vector_store.reset_default_store()
        server.close()


async def test_replacement_isolated_until_switch_and_previous_route_retained(
    factory, cluster, monkeypatch
):
    async with factory() as session:
        public = Complaint(narrative="Public", cfpb_complaint_id="1", product="Cards", issue="Fee")
        staff = Complaint(narrative="Internal", product="Mortgage", input_revision=2)
        session.add_all([public, staff, Complaint(narrative="  ")])
        await enqueue_job(session, staff, JobKind.index, payload={"key_entities": ["entity"]})
        await session.commit()

    vector = [1.0] + [0.0] * 383
    active = vector_store.get_default_store()
    active.upsert_complaint(public.id, vector, {"old": True})
    monkeypatch.setattr(backfill, "AsyncSessionLocal", factory)
    monkeypatch.setattr(backfill, "embed_batch", lambda texts, *_: [vector for _ in texts])
    await backfill.populate(2, None, new_collection=REPLACEMENT)
    cluster.create_payload_index.assert_called_once_with(
        collection_name=REPLACEMENT,
        field_name="product",
        field_schema=qm.PayloadSchemaType.KEYWORD,
        wait=True,
    )
    cluster.close.assert_called_once()
    assert vector_store.get_default_store() is active
    assert active.collection_count() == 1
    assert active.search_similar(vector)[0].payload == {"old": True}

    monkeypatch.setattr(settings, "qdrant_collection", REPLACEMENT)
    vector_store.reset_default_store()
    replacement = vector_store.get_default_store()
    assert replacement.collection_count() == 2
    assert (
        replacement.search_similar(vector, {"product": "Cards"})[0].payload["narrative_preview"]
        == "Public"
    )
    private = replacement.search_similar(vector, {"product": "Mortgage"})[0]
    assert private.payload["input_revision"] == 2
    assert private.payload["key_entities"] == ["entity"]
    assert "narrative_preview" not in private.payload
    monkeypatch.setattr("app.workers.index_worker.embed_text", lambda _: vector)
    assert await IndexWorker(graph_store=AsyncMock(), session_factory=factory).run_once()
    assert replacement.collection_count() == 2
    assert replacement.search_similar(vector, {"product": "Mortgage"})[0].payload == private.payload

    monkeypatch.setattr(settings, "qdrant_collection", vector_store.COLLECTION_NAME)
    vector_store.reset_default_store()
    previous = vector_store.get_default_store()
    assert previous.collection_count() == 1
    assert previous.search_similar(vector)[0].payload == {"old": True}


@pytest.mark.parametrize(
    "name", ["", "another_app", "complaint_embeddings_", "complaint_embeddings_a/b"]
)
def test_invalid_target_never_connects(monkeypatch, name):
    monkeypatch.setenv("QDRANT_COLLECTION", name)
    no_client = Mock(side_effect=AssertionError("unexpected connection"))
    monkeypatch.setattr(vector_store, "_configured_client", no_client)
    with pytest.raises(ValueError):
        Settings(_env_file=None)
    with pytest.raises(ValueError):
        vector_store.create_replacement_store(name)
    no_client.assert_not_called()


async def test_replacement_rejects_limit_active_legacy_and_occupied_names(cluster, monkeypatch):
    monkeypatch.setattr(settings, "qdrant_collection", "complaint_embeddings_current")
    for name in (vector_store.COLLECTION_NAME, settings.qdrant_collection):
        with pytest.raises(ValueError, match="serving collection"):
            await backfill.populate(4, None, new_collection=name)
    with pytest.raises(ValueError, match="full source"):
        await backfill.populate(4, 1, new_collection=REPLACEMENT)
    cluster.collection_exists.assert_not_called()
    VectorStore(cluster, collection_name=REPLACEMENT).ensure_collection()
    with pytest.raises(ValueError, match="existing collection"):
        await backfill.populate(4, None, new_collection=REPLACEMENT)
    assert cluster.create_collection.call_count == 1
    cluster.create_payload_index.assert_not_called()
    cluster.upsert.assert_not_called()


def test_create_collision_and_failed_index_stop_before_write(cluster):
    cluster.create_collection.return_value = False
    with pytest.raises(RuntimeError, match="creation"):
        vector_store.create_replacement_store(REPLACEMENT)
    cluster.create_payload_index.assert_not_called()
    cluster.create_collection.return_value = True
    cluster.create_payload_index.return_value = qm.UpdateResult(status=qm.UpdateStatus.WAIT_TIMEOUT)
    with pytest.raises(RuntimeError, match="product filter index"):
        vector_store.create_replacement_store(REPLACEMENT)
    assert cluster.close.call_count == 2
    cluster.upsert.assert_not_called()


def test_unknown_empty_or_incompatible_route_never_creates_or_falls_back(cluster, monkeypatch):
    monkeypatch.setattr(settings, "qdrant_collection", REPLACEMENT)
    with pytest.raises(ValueError):
        vector_store.get_default_store()
    cluster.create_collection.assert_not_called()
    VectorStore(cluster, collection_name=REPLACEMENT).ensure_collection()
    with pytest.raises(ValueError, match="empty replacement"):
        vector_store.get_default_store()
    bad = "complaint_embeddings_other"
    VectorStore(cluster, collection_name=bad, dim=2).ensure_collection()
    monkeypatch.setattr(settings, "qdrant_collection", bad)
    with pytest.raises(ValueError, match="Incompatible"):
        vector_store.get_default_store()
    assert cluster.create_collection.call_count == 2
    assert not cluster.collection_exists(vector_store.COLLECTION_NAME)


def test_replacement_requires_usable_product_filter_in_strict_mode(cluster, monkeypatch):
    monkeypatch.setattr(settings, "qdrant_collection", REPLACEMENT)
    store = VectorStore(cluster, collection_name=REPLACEMENT)
    store.ensure_collection()
    info = cluster.get_collection(REPLACEMENT)
    info.config.strict_mode_config = qm.StrictModeConfigOutput(
        enabled=True, unindexed_filtering_retrieve=False
    )
    cluster.get_collection.return_value = info
    cluster.count.return_value = qm.CountResult(count=1)
    with pytest.raises(ValueError, match="product keyword index"):
        vector_store.get_default_store()
    cluster.create_payload_index.assert_not_called()
    info.payload_schema["product"] = qm.PayloadIndexInfo(
        data_type=qm.PayloadSchemaType.KEYWORD, points=1
    )
    assert vector_store.get_default_store().collection_name == REPLACEMENT


@pytest.mark.parametrize(
    "failure", ["unexpected_id", "revision_type", "extra_point", "interrupted", "blank"]
)
async def test_incomplete_rebuild_never_switches_or_deletes(factory, cluster, monkeypatch, failure):
    async with factory() as session:
        session.add(Complaint(narrative=" " if failure == "blank" else "Synthetic"))
        await session.commit()
    active = vector_store.get_default_store()
    monkeypatch.setattr(backfill, "AsyncSessionLocal", factory)
    monkeypatch.setattr(backfill, "embed_batch", lambda *args: [[1.0] * 384])
    if failure in ("unexpected_id", "revision_type"):
        retrieve = cluster.retrieve

        def corrupt(**kwargs):
            assert not kwargs["with_vectors"]
            row = retrieve(**kwargs)[0]
            if failure == "unexpected_id":
                row.id = "different"
            else:
                row.payload["input_revision"] = True
            return [row]

        cluster.retrieve = corrupt
    elif failure == "extra_point":
        cluster.count.return_value = qm.CountResult(count=2)
    elif failure == "interrupted":
        cluster.upsert.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        await backfill.populate(1, None, new_collection=REPLACEMENT)
    assert vector_store.get_default_store() is active
    cluster.delete_collection.assert_not_called()
    cluster.close.assert_called_once()
