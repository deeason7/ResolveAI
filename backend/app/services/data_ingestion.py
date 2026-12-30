"""
Bulk ingest a normalized CFPB CSV into the complaints table.

The downloader script writes a CSV with our internal column names so this
service can stream it row by row and commit once per logical batch. Each batch
uses bounded multi-row inserts with Postgres ON CONFLICT DO NOTHING, keyed on
cfpb_complaint_id.
"""

from __future__ import annotations

import asyncio
import csv
import logging
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.database import AsyncSessionLocal
from app.models.complaint import Complaint

log = logging.getLogger(__name__)

# asyncpg allows at most 32,767 bound arguments per statement. Budget for one
# bind per table column per row, including values provided by ORM defaults.
_MAX_INSERT_ROWS = 32767 // len(Complaint.__table__.columns)


class InvalidImport(ValueError):
    """A file cannot be interpreted as normalized CFPB records."""


@dataclass
class IngestResult:
    rows_read: int = 0
    rows_inserted: int = 0
    duplicates: int = 0
    missing_ids: int = 0
    missing_narratives: int = 0
    invalid_rows: int = 0
    malformed_dates: int = 0
    batches: int = 0
    elapsed_seconds: float = 0

    @property
    def rows_skipped(self) -> int:
        return self.missing_ids + self.missing_narratives + self.invalid_rows


_REQUIRED = {"complaint_id", "consumer_complaint_narrative"}
_OPTIONAL = ("product", "sub_product", "issue", "sub_issue", "company", "company_response", "state")
_LENGTHS = {
    name: Complaint.__table__.columns[name].type.length
    for name in ("cfpb_complaint_id", *_OPTIONAL)
}


def _parse_date(value: str) -> datetime | None:
    # An invalid or absent date cannot establish an earlier report for retrieval.
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ].+)?", value):
        return None
    try:
        received = datetime.fromisoformat(value)
        if received.tzinfo is not None:
            received = received.astimezone(UTC).replace(tzinfo=None)
        return received
    except (ValueError, OverflowError):
        return None


def _map_row(row: dict[str, str], counts: IngestResult) -> dict | None:
    # DictReader uses a null key for extra columns and null values for missing ones.
    if None in row or any(value is None or "\x00" in value for value in row.values()):
        counts.invalid_rows += 1
        return None
    source_id = row["complaint_id"].strip()
    if not source_id:
        counts.missing_ids += 1
        return None
    narrative = row["consumer_complaint_narrative"].strip()
    if not narrative:
        counts.missing_narratives += 1
        return None
    fields = {key: row.get(key, "").strip() or None for key in _OPTIONAL}
    fields["cfpb_complaint_id"] = source_id
    if any(len(fields[key] or "") > limit for key, limit in _LENGTHS.items()):
        counts.invalid_rows += 1
        return None
    raw_date = row.get("date_received", "").strip()
    received = _parse_date(raw_date)
    if raw_date and received is None:
        counts.malformed_dates += 1
    return {**fields, "narrative": narrative, "date_received": received}


def _read_batch(reader: csv.DictReader, size: int, counts: IngestResult) -> list[dict]:
    """Read one logical batch off the event loop, including any skipped lines."""
    batch = []
    try:
        headers = reader.fieldnames or []
        if not _REQUIRED.issubset(headers) or len(set(headers)) != len(headers):
            raise InvalidImport(
                "CSV needs unique headers including complaint_id and consumer_complaint_narrative"
            )
        for row in reader:
            counts.rows_read += 1
            mapped = _map_row(row, counts)
            if mapped is not None:
                batch.append(mapped)
                if len(batch) == size:
                    break
    except (csv.Error, UnicodeDecodeError):
        raise InvalidImport("Invalid UTF-8 CSV. Earlier committed batches are retained.") from None
    return batch


@asynccontextmanager
async def _session():
    """Internal session manager — own transactions so we can commit per batch."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def _flush_batch(batch: list[dict]) -> int:
    """Commit one logical batch and return the number of rows inserted."""
    if not batch:
        return 0

    inserted = 0
    async with _session() as session:
        for start in range(0, len(batch), _MAX_INSERT_ROWS):
            stmt = (
                pg_insert(Complaint)
                .values(batch[start : start + _MAX_INSERT_ROWS])
                .on_conflict_do_nothing(index_elements=["cfpb_complaint_id"])
            )
            result = await session.exec(stmt)
            # PostgreSQL rowcount excludes conflicts.
            if result.rowcount is None or result.rowcount < 0:
                raise RuntimeError("Insert count unavailable")
            inserted += result.rowcount
        await session.commit()
    return inserted


async def ingest_cfpb_csv(
    csv_path: Path | str,
    batch_size: int = 1500,
) -> IngestResult:
    """Stream a normalized CFPB CSV, committing every `batch_size` valid rows."""
    if not 1 <= batch_size <= 50_000:
        raise ValueError("batch_size must be between 1 and 50000")
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError("CSV not found")

    started = time.monotonic()
    counts = IngestResult()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        while batch := await asyncio.to_thread(_read_batch, reader, batch_size, counts):
            inserted = await _flush_batch(batch)
            counts.rows_inserted += inserted
            counts.duplicates += len(batch) - inserted
            counts.batches += 1
            log.info(
                "batch %d: read=%d inserted=%d conflicts=%d",
                counts.batches,
                counts.rows_read,
                inserted,
                len(batch) - inserted,
            )

    counts.elapsed_seconds = time.monotonic() - started
    log.info("ingest complete: %s", counts)
    return counts
