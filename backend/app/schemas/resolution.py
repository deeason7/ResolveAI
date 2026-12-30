"""
API contracts for the resolution endpoints.

Same separation-of-schemas discipline as complaints: the ORM row never leaves
the service boundary. ``ResolutionRead`` re-validates the persisted
``guardrail_violations`` dicts back into ``GuardrailViolation`` models, so API
consumers get the typed shape, not whatever the jsonb column happens to hold.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.models.job import JobStatus
from app.models.resolution import GuardrailStatus
from app.schemas.guardrails import GuardrailChecks, GuardrailViolation


class ResolutionRead(BaseModel):
    """One resolution draft, as returned by GET endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    complaint_id: uuid.UUID
    version: int
    case_version: int
    input_revision: int
    legacy_provenance: bool
    author_id: uuid.UUID | None = None
    author_reason: str | None = None
    review_action: Literal["approved", "rejected"] | None = None
    draft_text: str
    guardrail_status: GuardrailStatus
    guardrail_notes: str | None = None
    guardrail_checks: GuardrailChecks | None = None
    guardrail_violations: list[GuardrailViolation] | None = None
    reasoning_summary: str | None = None
    created_at: datetime
    updated_at: datetime


class ResolutionQueued(BaseModel):
    """202 body for the async trigger endpoints (generate, reject)."""

    complaint_id: uuid.UUID
    job_id: uuid.UUID
    status: JobStatus = JobStatus.queued


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resolution_id: uuid.UUID
    expected_case_version: int = Field(ge=1, strict=True)


class ApproveRequest(ReviewRequest):
    confirm_manual_review: bool = Field(default=False, strict=True)


class ManualDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_case_version: int = Field(ge=1, strict=True)
    base_resolution_id: uuid.UUID | None
    draft_text: str = Field(min_length=1, max_length=20_000)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]

    @field_validator("draft_text", "reason")
    @classmethod
    def _valid_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Provide non-whitespace text")
        if "\x00" in value:
            raise ValueError("Text cannot contain a null character")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Text must be valid UTF-8") from error
        return value


class ResolutionExportRequest(ReviewRequest):
    """Identify the approved revision to export."""


class RejectRequest(ReviewRequest):
    """Human reviewer's rejection — feedback is fed to the regeneration prompt."""

    feedback: str = Field(
        min_length=10,
        max_length=2000,
        description="What's wrong with the draft and what the next one must fix",
    )


class ReviewOutcome(BaseModel):
    """200 body for the approve endpoint."""

    complaint_id: uuid.UUID
    resolution_id: uuid.UUID
    version: int
    action: Literal["approved"]
    complaint_status: str
    case_version: int
