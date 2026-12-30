"""
Pydantic I/O contracts for the resolution agent's four tools.

Every tool gets an explicit input and output model so the orchestrator (and the
tests) pass validated, structured data between steps instead of loose dicts —
the same separation-of-schemas discipline used for classification.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.classification import ComplaintClassification


class PublicComplaintContext(BaseModel):
    """Excerpt from an earlier import. Only PostgreSQL supplies the text."""

    complaint_id: str
    date_received: date
    narrative_preview: str
    similarity_score: float


# --- Tool 2: lookup_regulations (Neo4j graph traversal) ---


class LookupRegulationsInput(BaseModel):
    """Find reference candidates for a product and optional issue."""

    product: str = Field(description="Financial product category from the complaint")
    issue: str | None = Field(
        default=None,
        description="Optional issue type. Present -> Product->Issue->Regulation; "
        "absent -> product-level regulations.",
    )


class DraftCitation(BaseModel):
    """Fields the drafting model must copy from a supplied reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1, max_length=80)
    version: str = Field(min_length=1, max_length=32)
    label: str = Field(min_length=1, max_length=160)
    excerpt: str = Field(min_length=1, max_length=500)


class RegulationResult(BaseModel):
    """Dated reference selected by the server. Text verification is separate from applicability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation: DraftCitation
    url: str = Field(pattern=r"^https://www\.govinfo\.gov/content/pkg/", max_length=300)
    scope: str = Field(min_length=1, max_length=250)
    text_checked_on: date
    effective_date: date | None = None


# --- Tool 3: check_company_history (Neo4j aggregation) ---


class CompanyHistoryInput(BaseModel):
    """Look up descriptive company counts in the graph."""

    company_name: str = Field(description="Company named in the complaint")


class CompanyHistoryResult(BaseModel):
    """Graph counts do not establish fault, violations or consumer outcomes."""

    company_name: str
    total_complaints: int = 0
    top_products: list[str] = Field(default_factory=list)


# --- Tool 4: draft_response (LLM structured generation) ---

Tone = Literal["empathetic", "firm", "escalatory"]


class DraftResponseInput(BaseModel):
    """Everything the drafting LLM needs, gathered by tools 1-3."""

    complaint_narrative: str
    classification: ComplaintClassification
    public_reports: list[PublicComplaintContext] = Field(default_factory=list)
    regulations: list[RegulationResult] = Field(default_factory=list)
    company_profile: CompanyHistoryResult | None = None


class DraftedResponse(BaseModel):
    """Structured output. The engine validates text length and checks each reference."""

    model_config = ConfigDict(extra="forbid")

    response_text: str = Field(min_length=1, description="The drafted resolution response")
    tone: Tone = Field(description="Overall tone the response strikes")
    cited_regulations: list[DraftCitation] = Field(
        default_factory=list,
        max_length=2,
        description="Exact citation objects from the supplied references",
    )
    recommended_actions: list[str] = Field(
        default_factory=list, description="Concrete next steps for the consumer"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Agent's self-rated confidence in [0, 1]")
