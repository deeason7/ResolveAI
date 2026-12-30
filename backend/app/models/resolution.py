"""Resolution ORM model — each row is one drafted response for a complaint."""

import uuid
from datetime import datetime
from enum import Enum

from sqlalchemy import JSON, CheckConstraint, UniqueConstraint, false
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel

from app.models.types import EnumString


class GuardrailStatus(str, Enum):
    pending = "pending"
    passed = "passed"
    failed = "failed"
    escalated = "escalated"  # no verdict possible (e.g. LLM down) — human takes over


class Resolution(SQLModel, table=True):
    __tablename__ = "resolutions"
    # Writers allocate versions while holding the parent case lock; uniqueness
    # remains a database backstop for callers that violate that protocol.
    __table_args__ = (
        UniqueConstraint("complaint_id", "version", name="uq_resolution_complaint_version"),
        CheckConstraint("input_revision >= 1", name="ck_resolution_input_revision"),
        CheckConstraint(
            "guardrail_checks IS NULL OR (author_id IS NULL AND NOT legacy_provenance)",
            name="ck_resolution_check_source",
        ),
        CheckConstraint(
            "(author_id IS NULL AND author_reason IS NULL) OR "
            "(author_id IS NOT NULL AND author_reason IS NOT NULL AND "
            "length(trim(author_reason)) > 0 AND guardrail_status = 'pending' "
            "AND NOT legacy_provenance)",
            name="ck_resolution_manual_authorship",
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    complaint_id: uuid.UUID = Field(foreign_key="complaints.id", index=True)

    version: int = Field(default=1)  # increments on each saved revision
    input_revision: int = Field(default=1, sa_column_kwargs={"server_default": "1"})
    legacy_provenance: bool = Field(default=False, sa_column_kwargs={"server_default": false()})
    author_id: uuid.UUID | None = Field(default=None, foreign_key="users.id")
    author_reason: str | None = Field(default=None, max_length=500)
    draft_text: str
    # EnumString: same enum-as-VARCHAR mapping as Complaint.status / User.role —
    # stores the value, round-trips back as the enum (no isinstance() guards).
    guardrail_status: GuardrailStatus = Field(
        default=GuardrailStatus.pending,
        sa_type=EnumString(GuardrailStatus),
    )
    guardrail_notes: str | None = None
    # SQL NULL preserves the distinction between older drafts and measured checks.
    guardrail_checks: dict | None = Field(
        default=None,
        sa_type=JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql"),
    )
    # Structured violations (schemas.guardrails.GuardrailViolation dumps), so the
    # dashboard can filter by layer/code without parsing prose. JSONB on Postgres
    # for indexable filtering; plain JSON on SQLite in tests.
    guardrail_violations: list[dict] | None = Field(
        default=None,
        sa_type=JSON().with_variant(JSONB(), "postgresql"),
    )

    # Tool and validation events for the reviewer.
    reasoning_summary: str | None = None

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
