"""Regression tests for bounded PostgreSQL CSV inserts."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from sqlalchemy.dialects.postgresql.asyncpg import PGDialect_asyncpg
from sqlmodel.ext.asyncio.session import AsyncSession

from app.schemas.complaint import BulkImportRequest
from app.services import data_ingestion


@pytest.fixture
def import_session(monkeypatch):
    session = MagicMock(spec=AsyncSession)
    context = MagicMock()
    context.__aenter__.return_value = session
    session_factory = Mock(return_value=context)
    monkeypatch.setattr(data_ingestion, "AsyncSessionLocal", session_factory)
    return session, session_factory


async def test_default_api_batch_stays_within_asyncpg_limit(tmp_path, import_session):
    session, session_factory = import_session
    path = tmp_path / "complaints.csv"
    request = BulkImportRequest(path=str(path))
    # Repeat the first ID at the end so the conflict crosses statement boundaries.
    rows = [f"{index},Synthetic complaint\n" for index in range(request.batch_size - 1)]
    path.write_text(
        "complaint_id,consumer_complaint_narrative\n" + "".join(rows) + rows[0],
        encoding="utf-8",
    )
    dialect = PGDialect_asyncpg()
    inserted_ids = set()

    async def execute(statement):
        compiled = statement.compile(dialect=dialect)
        assert compiled.positiontup is not None
        assert len(compiled.positiontup) <= 32767
        size_before = len(inserted_ids)
        inserted_ids.update(
            value
            for name, value in compiled.params.items()
            if name.startswith("cfpb_complaint_id_")
        )
        return SimpleNamespace(rowcount=len(inserted_ids) - size_before)

    session.execute.side_effect = execute

    result = await data_ingestion.ingest_cfpb_csv(path, batch_size=request.batch_size)

    assert result.rows_read == request.batch_size
    assert result.rows_inserted == request.batch_size - 1
    assert result.rows_skipped == 0
    assert result.batches == 1
    session_factory.assert_called_once_with()
    assert session.execute.await_count > 1
    assert session.method_calls[-1] == call.commit()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_called()


async def test_later_statement_failure_rolls_back_the_logical_batch(monkeypatch, import_session):
    session, session_factory = import_session
    monkeypatch.setattr(data_ingestion, "_MAX_INSERT_ROWS", 2, raising=False)
    session.execute.side_effect = [
        SimpleNamespace(rowcount=2),
        RuntimeError("simulated SQL execution failure"),
    ]
    batch = [
        {"cfpb_complaint_id": str(index), "narrative": "Synthetic complaint"} for index in range(3)
    ]

    with pytest.raises(RuntimeError, match="simulated SQL execution failure"):
        await data_ingestion._flush_batch(batch)

    session_factory.assert_called_once_with()
    assert session.execute.await_count == 2
    session.commit.assert_not_called()
    session.rollback.assert_awaited_once()
