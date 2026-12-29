"""
Qdrant wrapper for the `complaint_embeddings` collection.

Why this shape:
  - We package the (client, collection_name, dim) triple as a small class
    because they always travel together — passing them around as separate
    function args would force every caller to remember "oh yeah, dim is 384
    and the collection is called complaint_embeddings". The class is the
    natural seam for tests (inject a :memory: client) and for swapping
    collections later (e.g., a separate `regulation_embeddings`).
  - The original collection can bootstrap a local installation. A versioned
    collection must already exist when selected for serving. A fresh build
    uses create-only semantics so it cannot overwrite a previous attempt.
  - Filters are exposed as a plain dict (`{"product": "Mortgage"}`) instead
    of Qdrant's FieldCondition DSL. That keeps callers decoupled from the
    Qdrant SDK — if we ever migrate to pgvector or Weaviate, only this file
    changes. The translation happens in `_build_filter`.
  - Point IDs are the Postgres complaint UUID, stringified. Qdrant accepts
    str-UUID natively and stores it efficiently. This gives us a direct,
    stable lookup back to the source row without an auxiliary mapping table.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import DEFAULT_QDRANT_COLLECTION, ComplaintCollection, settings
from app.services.embedder import EMBEDDING_DIM

log = logging.getLogger(__name__)

COLLECTION_NAME = DEFAULT_QDRANT_COLLECTION


@dataclass
class SimilarComplaint:
    """A single search hit. Score is cosine similarity in [-1, 1]; higher is closer."""

    complaint_id: str
    score: float
    payload: dict[str, Any]


@dataclass
class ComplaintPoint:
    """One row to upsert: stable id + the embedding + searchable payload."""

    complaint_id: str | UUID
    embedding: list[float]
    payload: dict[str, Any]


class VectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = COLLECTION_NAME,
        dim: int = EMBEDDING_DIM,
    ):
        self.client = client
        self.collection_name = collection_name
        self.dim = dim

    # --- Collection lifecycle ---

    def ensure_collection(self) -> bool:
        """Create the collection if missing. Returns True if newly created."""
        if self.client.collection_exists(self.collection_name):
            return False
        self.create_collection()
        return True

    def create_collection(self) -> None:
        """Create once. Any collision or unconfirmed creation stops the caller."""
        log.info(
            "creating Qdrant collection %s (dim=%d, distance=COSINE)",
            self.collection_name,
            self.dim,
        )
        created = self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
        )
        if not created:
            raise RuntimeError("Qdrant did not confirm collection creation")

    def require_populated_collection(self) -> None:
        """A routing typo must never create an empty replacement."""
        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if (
            not isinstance(vectors, qm.VectorParams)
            or vectors.size != self.dim
            or vectors.distance != qm.Distance.COSINE
            or vectors.datatype not in (None, qm.Datatype.FLOAT32)
            or vectors.multivector_config is not None
        ):
            raise ValueError("Incompatible complaint vector configuration")
        strict = info.config.strict_mode_config
        if strict and strict.enabled and strict.unindexed_filtering_retrieve is False:
            product = info.payload_schema.get("product")
            if product is None or product.data_type != qm.PayloadSchemaType.KEYWORD:
                raise ValueError("Strict-mode complaint search requires a product keyword index")
        if not self.collection_count():
            raise ValueError("Refusing to serve an empty replacement collection")

    def collection_count(self) -> int:
        """Total points currently in the collection. Useful for verification."""
        info = self.client.count(collection_name=self.collection_name, exact=True)
        return info.count

    # --- Writes ---

    def upsert_complaint(
        self,
        complaint_id: str | UUID,
        embedding: list[float],
        payload: dict[str, Any],
    ) -> None:
        """Upsert a single point. Use upsert_batch for any non-trivial volume."""
        self._validate_vector(embedding)
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                qm.PointStruct(
                    id=str(complaint_id),
                    vector=embedding,
                    payload=payload,
                )
            ],
        )

    def upsert_batch(self, points: list[ComplaintPoint]) -> int:
        """Upsert many points in one round-trip. Returns the count upserted."""
        if not points:
            return 0
        for p in points:
            self._validate_vector(p.embedding)
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                qm.PointStruct(
                    id=str(p.complaint_id),
                    vector=p.embedding,
                    payload=p.payload,
                )
                for p in points
            ],
        )
        return len(points)

    # --- Reads ---

    def verify_payloads(self, points: list[ComplaintPoint]) -> None:
        """Compare a bounded rebuild batch by ID without logging case data."""
        expected = {str(p.complaint_id): p.payload for p in points}
        rows = self.client.retrieve(
            collection_name=self.collection_name,
            ids=list(expected),
            with_payload=True,
            with_vectors=False,
        )
        actual = {str(row.id): row.payload for row in rows}
        # Python dictionary equality treats True as 1. Revisions must retain their type.
        if (
            len(expected) != len(points)
            or len(rows) != len(expected)
            or json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True)
        ):
            raise RuntimeError("Replacement point IDs or payloads differ from the source batch")

    def search_similar(
        self,
        embedding: list[float],
        filters: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> list[SimilarComplaint]:
        """
        Find the most similar complaints, optionally narrowed by metadata.

        `filters` is a flat dict, e.g. {"product": "Mortgage", "state": "CA"}.
        All conditions are AND-ed. None values are dropped.
        """
        self._validate_vector(embedding)
        query_filter = self._build_filter(filters)
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            SimilarComplaint(
                complaint_id=str(p.id),
                score=p.score,
                payload=p.payload or {},
            )
            for p in result.points
        ]

    # --- Internals ---

    def _validate_vector(self, vec: list[float]) -> None:
        if len(vec) != self.dim:
            raise ValueError(f"embedding dimension mismatch: got {len(vec)}, expected {self.dim}")

    @staticmethod
    def _build_filter(filters: dict[str, Any] | None) -> qm.Filter | None:
        if not filters:
            return None
        clean = {k: v for k, v in filters.items() if v is not None}
        if not clean:
            return None
        return qm.Filter(
            must=[qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in clean.items()]
        )


def _configured_client() -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def create_replacement_store(name: str) -> VectorStore:
    """Build separately from the cached serving client. The caller owns this client."""
    name = TypeAdapter(ComplaintCollection).validate_python(name)
    if name in (COLLECTION_NAME, settings.qdrant_collection):
        raise ValueError("A rebuild needs a new collection distinct from the serving collection")
    store = VectorStore(_configured_client(), collection_name=name)
    try:
        if store.client.collection_exists(name):
            raise ValueError("Refusing to reuse an existing collection")
        store.create_collection()
        # Both the dashboard and the agent can filter similarity by product.
        result = store.client.create_payload_index(
            collection_name=name,
            field_name="product",
            field_schema=qm.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        if result.status != qm.UpdateStatus.COMPLETED:
            raise RuntimeError("Qdrant did not confirm the product filter index")
    except Exception:
        store.client.close()
        raise
    return store


@lru_cache(maxsize=1)
def get_default_store() -> VectorStore:
    """All readers and workers use the same configured collection until restart."""
    store = VectorStore(_configured_client(), collection_name=settings.qdrant_collection)
    try:
        if store.collection_name == COLLECTION_NAME:
            store.ensure_collection()
        else:
            store.require_populated_collection()
    except Exception:
        store.client.close()
        raise
    return store


def reset_default_store() -> None:
    """Drop the singleton. Test hook only."""
    get_default_store.cache_clear()
