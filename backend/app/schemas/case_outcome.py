"""Staff requests for simulated delivery and case closure."""

from typing import Annotated

from pydantic import StringConstraints, field_validator

from app.models.complaint import CaseOutcome
from app.schemas.resolution import ResolutionExportRequest


class CaseDeliveryRequest(ResolutionExportRequest):
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Reason cannot contain a null character")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Reason must be valid UTF-8") from error
        return value


class CaseClosureRequest(CaseDeliveryRequest):
    outcome: CaseOutcome
