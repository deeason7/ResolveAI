"""
The resolution agent's four tools.

Each tool is a standalone ``async`` function that wraps one capability the
system already has, and returns a validated schema from ``schemas.agent``:

    1. search_public_reports -> Qdrant rank and PostgreSQL eligibility
    2. lookup_regulations -> Neo4j product->regulation   (graph_store)
    3. check_company_history -> Neo4j company aggregate   (graph_store)
    4. draft_response     -> structured LLM generation    (llm_client)

Dependencies are injected as keyword args that default to the process-wide
singletons, so production calls them with no arguments while tests pass fakes.

Concurrency note: the graph tools are genuinely async (Neo4j async driver), so
they ``await`` directly. The embedder, the Qdrant client, and the LLM client are
all *synchronous* and I/O- or CPU-bound, so they are trampolined off the event
loop with ``asyncio.to_thread`` — the same pattern the classification worker
uses. Blocking the single event loop on a 1-second embed or a multi-second LLM
call would stall every other coroutine in the process.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from app.database import AsyncSessionLocal
from app.schemas.agent import (
    CompanyHistoryInput,
    CompanyHistoryResult,
    DraftedResponse,
    DraftResponseInput,
    LookupRegulationsInput,
    PublicComplaintContext,
    RegulationResult,
)
from app.schemas.complaint import SimilarityQuery
from app.services.agent.prompts import (
    SYSTEM_PROMPT,
    build_draft_prompt,
    build_regeneration_prompt,
)
from app.services.graph_store import GraphStore, get_default_graph_store
from app.services.llm_client import LLMClient, LLMResponse, get_llm_client
from app.services.references import select_references
from app.services.similarity import earlier_public_reports
from app.services.vector_store import VectorStore


async def search_public_reports(
    inp: SimilarityQuery,
    *,
    vector_store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
) -> list[PublicComplaintContext]:
    """Only earlier public excerpts may be used as background for a response."""
    async with session_factory() as session:
        items = await earlier_public_reports(session, inp, vector_store=vector_store)
    return [
        PublicComplaintContext(
            complaint_id=str(item.id),
            date_received=item.date_received.date(),
            narrative_preview=item.narrative_preview,
            similarity_score=item.similarity_score,
        )
        for item in items
    ]


# --- Tool 2: lookup_regulations ---


async def lookup_regulations(
    inp: LookupRegulationsInput,
    *,
    graph_store: GraphStore | None = None,
) -> list[RegulationResult]:
    """Use graph IDs for candidate discovery. Never send raw graph prose to the model."""
    store = graph_store or get_default_graph_store()
    candidates = await store.get_regulations(inp.product, inp.issue)
    return select_references(inp.product, {row.id for row in candidates})


# --- Tool 3: check_company_history ---


async def check_company_history(
    inp: CompanyHistoryInput,
    *,
    graph_store: GraphStore | None = None,
) -> CompanyHistoryResult | None:
    """Return descriptive counts without inferring fault from reports."""
    store = graph_store or get_default_graph_store()
    profile = await store.get_company_profile(inp.company_name)
    if profile is None:
        return None
    return CompanyHistoryResult(
        company_name=profile.name,
        total_complaints=profile.total_complaints,
        top_products=[pb.product for pb in profile.product_breakdown[:5]],
    )


# --- Tool 4: draft_response ---


@dataclass
class DraftOutcome:
    """A drafted response plus the call metadata the LLMOps tracker persists.

    Mirrors :class:`ClassificationOutcome`: the tool returns *what the model said*
    and *what the call cost*, and leaves the DB write to the caller (the
    resolution worker) so logging stays atomic with the domain write.
    """

    drafted: DraftedResponse
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    is_fallback: bool


async def draft_response(
    inp: DraftResponseInput,
    *,
    llm_client: LLMClient | None = None,
    feedback: str | None = None,
    previous_draft: str | None = None,
) -> DraftOutcome:
    """Draft a resolution from the gathered context via a structured LLM call.

    Unlike classification there is no deterministic fallback — a resolution can't
    be meaningfully faked — so a total provider outage propagates as
    :class:`LLMUnavailableError` for the orchestrator to turn into a
    flagged-for-human outcome.

    On a regeneration pass the caller supplies ``previous_draft`` + guardrail
    ``feedback``; both are appended as a follow-up user turn so the model revises
    with the original context still in view.
    """
    client = llm_client or get_llm_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_draft_prompt(inp)},
    ]
    if feedback and previous_draft is not None:
        messages.append(
            {"role": "user", "content": build_regeneration_prompt(previous_draft, feedback)}
        )
    # client.structured is synchronous (OpenAI-compatible sync SDK); keep it off the loop.
    resp: LLMResponse[DraftedResponse] = await asyncio.to_thread(
        client.structured, DraftedResponse, messages
    )
    return DraftOutcome(
        drafted=resp.data,
        provider=resp.provider.value,
        model=resp.model,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        latency_ms=resp.latency_ms,
        is_fallback=resp.is_fallback,
    )
