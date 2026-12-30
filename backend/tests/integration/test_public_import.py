"""PostgreSQL checks for separating imports from staff work and replaying a file."""

from datetime import datetime

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from app.models.complaint import Complaint
from app.schemas.complaint import BulkImportRequest, WorkView
from app.services import data_ingestion
from app.services.work_queue import staff_queue

pytestmark = pytest.mark.postgres


async def test_missing_source_ids_never_enter_staff_work(tmp_path, pg_sessionmaker, monkeypatch):
    monkeypatch.setattr(data_ingestion, "AsyncSessionLocal", pg_sessionmaker)
    path = tmp_path / "mixed.csv"
    path.write_text(
        "complaint_id,consumer_complaint_narrative,date_received\n"
        ",No source ID,2024-01-01\n"
        "  ,Whitespace ID,\n"
        " p1 ,First report,2024-01-01\n"
        "p2,   ,2024-01-02\n"
        "p1,Repeated source ID,2024-01-03\n",
        encoding="utf-8",
    )
    first = await data_ingestion.ingest_cfpb_csv(path, batch_size=1)
    replay = await data_ingestion.ingest_cfpb_csv(path, batch_size=1)
    async with pg_sessionmaker() as session:
        work = await staff_queue(session, WorkView.ready, [], limit=10, offset=0)
        assert sum(work.counts.values()) == 0
        public = await staff_queue(session, WorkView.public, [], limit=10, offset=0)
        assert public.total == 1
        assert public.items[0].narrative_preview == "First report"
    for result, inserted, duplicates in ((first, 1, 1), (replay, 0, 2)):
        assert result.rows_read == 5
        assert result.rows_inserted == inserted
        assert result.duplicates == duplicates
        assert result.rows_skipped == 3
        assert result.missing_ids == 2
        assert result.missing_narratives == 1
        assert result.batches == 2


async def test_default_api_batch_replays_without_changing_ids(
    tmp_path, pg_sessionmaker, monkeypatch
):
    monkeypatch.setattr(data_ingestion, "AsyncSessionLocal", pg_sessionmaker)
    path = tmp_path / "batch.csv"
    size = BulkImportRequest(path=str(path)).batch_size
    with path.open("w", encoding="utf-8") as stream:
        stream.write("complaint_id,consumer_complaint_narrative,date_received\n")
        for index in range(size - 2):
            stream.write(f"{index},Synthetic report,2024-01-01\n")
        stream.write("offset,Synthetic report,2024-01-02T01:00:00+02:00\n")
        stream.write("invalid,Synthetic report,2024-02-31\n")
        stream.write("0,Duplicate at next batch,2024-02-01\n")

    async def snapshot():
        async with pg_sessionmaker() as session:
            rows = (
                await session.exec(
                    select(Complaint.cfpb_complaint_id, Complaint.id, Complaint.date_received)
                )
            ).all()
        assert len(rows) == size
        return {key: (pk, received) for key, pk, received in rows}

    first = await data_ingestion.ingest_cfpb_csv(path, batch_size=size)
    saved = await snapshot()
    assert saved["0"][1] == datetime(2024, 1, 1)
    assert saved["offset"][1] == datetime(2024, 1, 1, 23)
    assert saved["invalid"][1] is None
    second = await data_ingestion.ingest_cfpb_csv(path, batch_size=size)
    assert await snapshot() == saved
    for result, inserted in ((first, size), (second, 0)):
        assert result.rows_read == size + 1
        assert result.batches == 2
        assert result.rows_skipped == 0
        assert result.rows_inserted == inserted
        assert result.duplicates == size + 1 - inserted
        assert result.malformed_dates == 1


async def test_failed_late_statement_rolls_back_its_whole_batch_then_replays(
    pg_sessionmaker, monkeypatch, tmp_path
):
    monkeypatch.setattr(data_ingestion, "AsyncSessionLocal", pg_sessionmaker)
    monkeypatch.setattr(data_ingestion, "_MAX_INSERT_ROWS", 1)
    async with pg_sessionmaker() as session:
        await session.exec(
            text(
                "ALTER TABLE complaints ADD CONSTRAINT synthetic_fixture "
                "CHECK (narrative <> 'Force failure')"
            )
        )
        await session.commit()
    path = tmp_path / "retry.csv"
    valid = "complaint_id,consumer_complaint_narrative\n1,One\n2,Two\n3,Three\n"
    path.write_text(valid + "4,Force failure\n", encoding="utf-8")
    with pytest.raises(IntegrityError):
        await data_ingestion.ingest_cfpb_csv(path, batch_size=2)
    async with pg_sessionmaker() as session:
        assert set((await session.exec(select(Complaint.cfpb_complaint_id))).all()) == {"1", "2"}
    path.write_text(valid + "4,Four\n", encoding="utf-8")
    replay = await data_ingestion.ingest_cfpb_csv(path, batch_size=2)
    assert replay.rows_read == 4 and replay.rows_skipped == 0
    assert replay.duplicates == replay.rows_inserted == 2
