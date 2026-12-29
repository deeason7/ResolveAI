"""
Backfill the configured Qdrant collection from Postgres or build a separate
replacement with --new-collection. Serving configuration stays unchanged.

Strategy:
  1. Stream complaints from Postgres in chunks (server-side cursor) so RAM
     stays flat regardless of table size.
  2. For each chunk, embed all narratives in one sentence-transformers
     batch — that's where the GPU-style speedup lives even on CPU
     (BLAS vectorization, fewer Python round-trips).
  3. Upsert the embedded chunk into Qdrant in one network call.
  4. Log progress every chunk; report wall-clock and rate at the end.

Usage (inside the api container):
    PYTHONPATH=/app python /scripts/populate_vector_db.py
    PYTHONPATH=/app python /scripts/populate_vector_db.py --limit 1000
    PYTHONPATH=/app python /scripts/populate_vector_db.py --chunk-size 512
    PYTHONPATH=/app python /scripts/populate_vector_db.py --new-collection complaint_embeddings_v2

Use a migrated database with the jobs table. Pause case changes and index
workers during a backfill. Qdrant accepts the last write for each complaint,
so a concurrent write from an earlier snapshot could replace a newer point.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

# Make `app.*` importable when invoked as `python /scripts/populate_vector_db.py`.
# Inside the docker container `/app` is the bind-mount root for the backend.
_BACKEND_DIR = Path("/app")
if _BACKEND_DIR.exists() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
else:
    # Local fallback: walk up from this file to find backend/
    _local = Path(__file__).resolve().parent.parent / "backend"
    if _local.exists():
        sys.path.insert(0, str(_local))

from app.database import AsyncSessionLocal  # noqa: E402
from app.models.complaint import Complaint  # noqa: E402
from app.services.embedder import embed_batch  # noqa: E402
from app.services.vector_payload import vector_input_query, vector_payload  # noqa: E402
from app.services.vector_store import (  # noqa: E402
    ComplaintPoint,
    VectorStore,
    create_replacement_store,
    get_default_store,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("populate_vector_db")

DEFAULT_CHUNK_SIZE = 256  # matches spec; also the embed batch size
MAX_CHUNK_SIZE = 1024
VectorInput = tuple[Complaint, dict | None]


async def _process_chunk(
    rows: list[VectorInput],
    store: VectorStore,
    *,
    verify: bool = False,
) -> tuple[int, int]:
    """Embed + upsert one chunk. Returns (embedded, skipped)."""
    valid = [(case, payload) for case, payload in rows if case.narrative.strip()]
    skipped = len(rows) - len(valid)
    if not valid:
        return 0, skipped

    texts = [case.narrative for case, _ in valid]
    # Embedding is CPU-bound and sync — push it off the event loop so the
    # remaining application tasks can continue during inference.
    vectors = await asyncio.to_thread(embed_batch, texts, len(texts), False)

    points = [
        ComplaintPoint(
            complaint_id=r.id,
            embedding=v,
            payload=vector_payload(r, payload),
        )
        for (r, payload), v in zip(valid, vectors, strict=True)
    ]
    await asyncio.to_thread(store.upsert_batch, points)
    if verify:
        await asyncio.to_thread(store.verify_payloads, points)
    return len(valid), skipped


async def populate(
    chunk_size: int, limit: int | None, *, new_collection: str | None = None
) -> None:
    if not 1 <= chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be between 1 and {MAX_CHUNK_SIZE}")
    if new_collection is None:
        store = await asyncio.to_thread(get_default_store)
        await _populate(store, chunk_size, limit, verify=False)
        return
    if limit is not None:
        raise ValueError("A replacement must cover the full source. Remove --limit")
    store = await asyncio.to_thread(create_replacement_store, new_collection)
    try:
        await _populate(store, chunk_size, None, verify=True)
    finally:
        await asyncio.to_thread(store.client.close)


async def _populate(
    store: VectorStore, chunk_size: int, limit: int | None, *, verify: bool
) -> None:
    log.info(
        "starting backfill into collection=%s (chunk_size=%d, limit=%s)",
        store.collection_name,
        chunk_size,
        limit if limit is not None else "all",
    )

    started = time.monotonic()
    total_embedded = 0
    total_skipped = 0
    chunks = 0

    async with AsyncSessionLocal() as session:
        stmt = vector_input_query().order_by(Complaint.id)
        if limit is not None:
            stmt = stmt.limit(limit)
        stmt = stmt.execution_options(yield_per=chunk_size)

        result = await session.stream(stmt)
        async for batch in result.partitions(chunk_size):
            chunk = [(case, metadata) for case, metadata in batch]
            embedded, skipped = await _process_chunk(chunk, store, verify=verify)
            total_embedded += embedded
            total_skipped += skipped
            chunks += 1
            log.info(
                "chunk %d embedded=%d skipped=%d total=%d",
                chunks,
                embedded,
                skipped,
                total_embedded,
            )

    elapsed = time.monotonic() - started
    final_count = await asyncio.to_thread(store.collection_count)
    if verify and (not total_embedded or final_count != total_embedded):
        raise RuntimeError("Replacement must have exactly one point per eligible complaint")
    log.info(
        "done: embedded=%d skipped=%d chunks=%d in %.1fs (%.0f rows/s); collection now has %d points",
        total_embedded,
        total_skipped,
        chunks,
        elapsed,
        total_embedded / elapsed if elapsed else 0,
        final_count,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Backfill Qdrant from the complaints table.", allow_abbrev=False
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Rows per embed+upsert batch (default: {DEFAULT_CHUNK_SIZE}).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many rows. Default: all.",
    )
    p.add_argument(
        "--new-collection",
        help="Create and verify a separate complaint_embeddings_<suffix> collection. Requires a full build.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    asyncio.run(
        populate(chunk_size=args.chunk_size, limit=args.limit, new_collection=args.new_collection)
    )


if __name__ == "__main__":
    main()
