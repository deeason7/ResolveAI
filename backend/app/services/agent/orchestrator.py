"""
The resolution agent's orchestration loop.

``ResolutionAgent.run()`` executes a *fixed* pipeline (not an LLM-chooses-its-
tools "autonomous" agent): gather grounding context, draft, validate, regenerate
on failure. A fixed DAG is the right call for a four-tool pipeline served partly
by a small local model — it's cheaper, reproducible, and far easier to guardrail
than letting the model decide which tool to call next.

The three context tools run concurrently. If one fails the reviewer sees a
missing source in the drafting steps. Without retrieved references, a declared
citation fails validation. A source match cannot establish legal applicability.

The public-report lookup uses a separate short-lived read session. Only the
worker commits draft and telemetry after rechecking the case and job lease.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from app.database import AsyncSessionLocal
from app.models.complaint import Complaint
from app.schemas.agent import (
    CompanyHistoryInput,
    CompanyHistoryResult,
    DraftedResponse,
    DraftResponseInput,
    LookupRegulationsInput,
    PublicComplaintContext,
    RegulationResult,
)
from app.schemas.classification import ComplaintClassification
from app.schemas.complaint import SimilarityQuery
from app.schemas.guardrails import (
    GuardrailChecks,
    GuardrailOutcome,
    GuardrailViolation,
    JudgeCallMetadata,
)
from app.services.agent.tools import (
    DraftOutcome,
    check_company_history,
    draft_response,
    lookup_regulations,
    search_public_reports,
)
from app.services.graph_store import GraphStore
from app.services.llm_client import LLMClient, LLMUnavailableError
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 2  # spec: up to 2 regenerations after the first draft

# Agent-level status. The resolution worker maps these onto Resolution.guardrail_status.
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"  # exhausted retries; needs human review
STATUS_UNAVAILABLE = "unavailable"  # no model output at all; needs human review


class GuardrailValidator(Protocol):
    """The seam ``services.guardrails.GuardrailEngine`` implements.

    Async because the real engine's tone layer is an LLM call; the programmatic
    layers simply don't await anything. ``GuardrailOutcome`` lives in
    ``schemas.guardrails`` (it is also the persistence shape) and is re-exported
    here so the consumer-side seam stays importable from one place.
    """

    async def validate(
        self, draft: DraftedResponse, context: DraftResponseInput
    ) -> GuardrailOutcome: ...


@dataclass
class AgentResult:
    """What ``run()`` returns; the worker turns this into DB rows.

    ``llm_calls`` are drafting calls; ``judge_calls`` are tone-check calls —
    kept separate because the LLMOps tracker logs them under different
    operations with different cost profiles.
    """

    drafted: DraftedResponse | None
    status: str
    reasoning_steps: list[str] = field(default_factory=list)
    llm_calls: list[DraftOutcome] = field(default_factory=list)
    judge_calls: list[JudgeCallMetadata] = field(default_factory=list)
    attempts: int = 0
    guardrail_checks: GuardrailChecks | None = None
    guardrail_feedback: str = ""
    guardrail_violations: list[GuardrailViolation] = field(default_factory=list)
    guardrail_scores: dict[str, int] = field(default_factory=dict)

    @property
    def reasoning_summary(self) -> str:
        """Recorded tool and validation steps for ``Resolution.reasoning_summary``."""
        return "\n".join(self.reasoning_steps)


class ResolutionAgent:
    """Orchestrates the four tools into a guardrail-validated resolution draft."""

    def __init__(
        self,
        complaint: Complaint,
        classification: ComplaintClassification,
        *,
        session_factory: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        llm_client: LLMClient | None = None,
        guardrails: GuardrailValidator,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_feedback: str | None = None,
        previous_draft_text: str | None = None,
    ) -> None:
        self.complaint = complaint
        self.classification = classification
        self.session_factory = session_factory
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.llm_client = llm_client
        if not callable(getattr(guardrails, "validate", None)):
            raise TypeError("A guardrail validator is required")
        self.guardrails = guardrails
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self.max_attempts = max_retries + 1
        # Human-reject path: seed attempt 1 as a regeneration over the rejected
        # draft, so the reviewer's feedback reaches the model the same way
        # guardrail feedback does. Both must be present to take effect (the
        # regeneration prompt quotes the previous draft).
        self.initial_feedback = initial_feedback or ""
        self.previous_draft_text = previous_draft_text

    async def run(self) -> AgentResult:
        """Execute the full pipeline and return a persistable result."""
        reasoning: list[str] = []
        public_reports, regulations, company = await self._gather_context(reasoning)

        draft_input = DraftResponseInput(
            complaint_narrative=self.complaint.narrative,
            classification=self.classification,
            public_reports=public_reports,
            regulations=regulations,
            company_profile=company,
        )
        return await self._draft_validate_loop(draft_input, reasoning)

    async def _gather_context(
        self, reasoning: list[str]
    ) -> tuple[list[PublicComplaintContext], list[RegulationResult], CompanyHistoryResult | None]:
        """Run the three grounding tools concurrently; failures degrade to empty."""
        tasks: dict[str, Any] = {
            "public_reports": search_public_reports(
                SimilarityQuery.for_case(
                    self.complaint, product=self.complaint.product, issue=self.complaint.issue
                ),
                session_factory=self.session_factory,
                vector_store=self.vector_store,
            )
        }
        # These tools need their key field; skip (don't fabricate) when it's absent.
        if self.complaint.product:
            tasks["regulations"] = lookup_regulations(
                LookupRegulationsInput(product=self.complaint.product, issue=self.complaint.issue),
                graph_store=self.graph_store,
            )
        if self.complaint.company:
            tasks["company"] = check_company_history(
                CompanyHistoryInput(company_name=self.complaint.company),
                graph_store=self.graph_store,
            )

        keys = list(tasks)
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        by_key = dict(zip(keys, results, strict=True))

        public_reports = self._unwrap(
            by_key.get("public_reports"),
            default=[],
            label="search_public_reports",
            reasoning=reasoning,
        )
        regulations = self._unwrap(
            by_key.get("regulations"), default=[], label="lookup_regulations", reasoning=reasoning
        )
        company = self._unwrap(
            by_key.get("company"), default=None, label="check_company_history", reasoning=reasoning
        )

        reasoning.append(
            f"context gathered: {len(public_reports)} earlier public reports, {len(regulations)} dated references, "
            f"company_profile={'yes' if company else 'no'}"
        )
        return public_reports, regulations, company

    @staticmethod
    def _unwrap(value: Any, *, default: Any, label: str, reasoning: list[str]) -> Any:
        """Return a gathered tool result, or ``default`` if it raised / was absent."""
        if isinstance(value, Exception):
            logger.warning("tool %s failed (%s)", label, type(value).__name__)
            reasoning.append(f"{label} failed ({type(value).__name__}); proceeding without it")
            return default
        if value is None:
            return default
        return value

    async def _draft_validate_loop(
        self, draft_input: DraftResponseInput, reasoning: list[str]
    ) -> AgentResult:
        """Draft, validate, and regenerate up to ``max_attempts`` times."""
        llm_calls: list[DraftOutcome] = []
        judge_calls: list[JudgeCallMetadata] = []
        feedback = self.initial_feedback
        last_draft: DraftedResponse | None = None
        last_guardrail: GuardrailOutcome | None = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                outcome = await draft_response(
                    draft_input,
                    llm_client=self.llm_client,
                    feedback=feedback or None,
                    previous_draft=(
                        last_draft.response_text if last_draft else self.previous_draft_text
                    ),
                )
            except LLMUnavailableError as exc:
                logger.error(
                    "draft attempt %d: providers unavailable (%s)", attempt, type(exc).__name__
                )
                reasoning.append(f"attempt {attempt}: LLM unavailable; flagged for human review")
                return AgentResult(
                    drafted=last_draft,
                    status=STATUS_UNAVAILABLE,
                    reasoning_steps=reasoning,
                    llm_calls=llm_calls,
                    judge_calls=judge_calls,
                    attempts=attempt - 1,
                    guardrail_checks=last_guardrail.checks if last_guardrail else None,
                    guardrail_feedback=last_guardrail.feedback if last_guardrail else "",
                    guardrail_violations=last_guardrail.violations if last_guardrail else [],
                    guardrail_scores=last_guardrail.scores if last_guardrail else {},
                )

            llm_calls.append(outcome)
            reasoning.append(
                f"attempt {attempt}: drafted via {outcome.provider} "
                f"(confidence={outcome.drafted.confidence:.2f}, tone={outcome.drafted.tone})"
            )

            guardrail = await self.guardrails.validate(outcome.drafted, draft_input)
            # Persist and retry the exact text the engine checked, even after failure.
            last_draft = guardrail.sanitized_draft or outcome.drafted
            last_guardrail = guardrail
            if guardrail.judge_call is not None:
                judge_calls.append(guardrail.judge_call)
            if guardrail.passed:
                scores_note = f" (tone scores: {guardrail.scores})" if guardrail.scores else ""
                reasoning.append(f"attempt {attempt}: guardrails passed{scores_note}")
                return AgentResult(
                    drafted=last_draft,
                    status=STATUS_PASSED,
                    reasoning_steps=reasoning,
                    llm_calls=llm_calls,
                    judge_calls=judge_calls,
                    attempts=attempt,
                    guardrail_checks=guardrail.checks,
                    guardrail_scores=guardrail.scores,
                )
            feedback = guardrail.feedback
            reasoning.append(f"attempt {attempt}: guardrails failed -> {feedback}")

        reasoning.append("max attempts reached; flagged for human review")
        return AgentResult(
            drafted=last_draft,
            status=STATUS_FAILED,
            reasoning_steps=reasoning,
            llm_calls=llm_calls,
            judge_calls=judge_calls,
            attempts=self.max_attempts,
            guardrail_feedback=feedback,
            guardrail_checks=last_guardrail.checks if last_guardrail else None,
            guardrail_violations=last_guardrail.violations if last_guardrail else [],
            guardrail_scores=last_guardrail.scores if last_guardrail else {},
        )
