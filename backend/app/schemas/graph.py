"""
Response schemas for the knowledge-graph API.

These are the wire shapes returned by graph_store queries and the /graph
routes. They're deliberately flat and display-oriented — a frontend graph
view or the Phase 4 agent consumes them directly, so we shape them for the
consumer, not for Neo4j's internal record format.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class Regulation(BaseModel):
    """A federal regulation node, as returned to callers."""

    id: str
    title: str
    cfr_reference: str
    summary: str
    key_provisions: list[str] = Field(default_factory=list)


class ProductBreakdown(BaseModel):
    """One row of a company's complaint distribution across products."""

    product: str
    count: int


class CompanyProfile(BaseModel):
    """Complaint volume and product mix. Legacy inference fields stay empty."""

    name: str
    snapshot_at: str | None = None
    total_complaints: int = 0
    risk_score: float | None = Field(default=None, deprecated=True)
    violations: list[str] = Field(
        default_factory=list,
        deprecated=True,
        description="No enforcement findings are tracked. Kept empty for older clients.",
    )
    product_breakdown: list[ProductBreakdown] = Field(default_factory=list)


class ResolutionPattern(BaseModel):
    """A reported response category, optionally scoped to a company."""

    pattern_type: str
    description: str
    success_rate: float | None = Field(default=None, deprecated=True)
    company_usage_count: int | None = Field(
        default=None,
        description="How many times the queried company used this pattern (None if no company scope).",
    )


class GraphNeighborhood(BaseModel):
    """A bounded subgraph around a node, shaped for a visualization library.

    The inner node/edge dicts are intentionally loose: their props vary by
    label and the frontend renders them generically, so we pin the top-level
    shape (nodes + edges) without over-constraining each element.
    """

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("nodes")
    @classmethod
    def _descriptive_fields(cls, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Older graphs contain speculative scores, success rates and descriptions.
        allowed = {"id", "name", "title", "cfr_reference", "pattern_type", "total_complaints"}
        return [
            {**node, "props": {k: v for k, v in node.get("props", {}).items() if k in allowed}}
            for node in nodes
        ]

    @field_validator("edges")
    @classmethod
    def _descriptive_links(cls, edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        labels = {
            "RESOLVED_WITH": "REPORTED_RESPONSE",
            "GOVERNED_BY": "REFERENCE_LINK",
            "APPLIES_TO": "REFERENCE_LINK",
            "ADDRESSES": "KEYWORD_MATCH",
        }
        return [
            {
                **edge,
                "type": labels.get(edge["type"], edge["type"]),
                "props": {
                    k: v for k, v in edge.get("props", {}).items() if k in {"count", "frequency"}
                },
            }
            for edge in edges
            if edge["type"] != "VIOLATED"
        ]
