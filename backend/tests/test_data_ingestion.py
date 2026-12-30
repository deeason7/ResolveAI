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

    session.exec.side_effect = execute

    result = await data_ingestion.ingest_cfpb_csv(path, batch_size=request.batch_size)

    assert result.rows_read == request.batch_size
    assert result.rows_inserted == request.batch_size - 1
    assert result.rows_skipped == 0
    assert result.batches == 1
    session_factory.assert_called_once_with()
    assert session.exec.await_count > 1
    assert session.method_calls[-1] == call.commit()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_called()


async def test_later_statement_failure_rolls_back_the_logical_batch(monkeypatch, import_session):
    session, session_factory = import_session
    monkeypatch.setattr(data_ingestion, "_MAX_INSERT_ROWS", 2, raising=False)
    session.exec.side_effect = [
        SimpleNamespace(rowcount=2),
        RuntimeError("simulated SQL execution failure"),
    ]
    batch = [
        {"cfpb_complaint_id": str(index), "narrative": "Synthetic complaint"} for index in range(3)
    ]

    with pytest.raises(RuntimeError, match="simulated SQL execution failure"):
        await data_ingestion._flush_batch(batch)

    session_factory.assert_called_once_with()
    assert session.exec.await_count == 2
    session.commit.assert_not_called()
    session.rollback.assert_awaited_once()


async def test_rejections_and_date_warnings_reconcile(tmp_path, import_session):
    session, _ = import_session
    session.exec.side_effect = [SimpleNamespace(rowcount=1), SimpleNamespace(rowcount=1)]
    path = tmp_path / "input.csv"
    path.write_text(
        "\ufeffcomplaint_id,consumer_complaint_narrative,date_received,state\n"
        "   , ,2024-01-01,CA\n"
        "1, ,2024-01-01,CA\n"
        "2,Accepted report,2023-02-29,NY\n"
        "2,Ignored duplicate,2023-01-01,CA\n"
        "3,Undated report,,\n"
        "4,Too many,values,CA,TX\n"
        "5,Incomplete\n"
        "6,Invalid state,2023-02-01,ABC\n"
        "7,NUL\x00byte,2024-01-03,CA\n" + "x" * 51 + ",Long identifier,,CA\n",
        encoding="utf-8",
    )
    result = await data_ingestion.ingest_cfpb_csv(path, batch_size=2)
    assert result.rows_read == 10
    assert result.rows_inserted == 2
    assert result.duplicates == 1
    assert result.rows_skipped == 7
    assert result.missing_ids == result.missing_narratives == result.malformed_dates == 1
    assert result.invalid_rows == 5
    assert result.rows_read == result.rows_inserted + result.duplicates + result.rows_skipped
    assert result.batches == 2


@pytest.mark.parametrize(
    "value", ["2024-13-01", "2023-02-29", "2024Z-01-01", "2024-01-01Z", "0001-01-01T01:00:00+04:00"]
)
def test_invalid_date_does_not_create_a_retrieval_cutoff(value):
    assert data_ingestion._parse_date(value) is None


async def test_invalid_batch_rejected_without_reading(tmp_path, import_session):
    _, factory = import_session
    with pytest.raises(ValueError, match="batch_size"):
        await data_ingestion.ingest_cfpb_csv(tmp_path / "missing.csv", batch_size=0)
    factory.assert_not_called()
