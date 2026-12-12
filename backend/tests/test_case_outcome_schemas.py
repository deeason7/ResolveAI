"""Case actions validate both the approved revision identity and staff reason."""

import uuid

import pytest
from pydantic import ValidationError

from app.models.complaint import CaseOutcome
from app.schemas.case_outcome import CaseClosureRequest, CaseDeliveryRequest


def test_delivery_and_closure_accept_a_trimmed_reason_and_unknown_outcome():
    payload = {
        "resolution_id": uuid.uuid4(),
        "expected_case_version": 3,
        "reason": "  No answer yet.  ",
    }
    assert CaseDeliveryRequest(**payload).reason == "No answer yet."
    assert CaseClosureRequest(**payload, outcome="unknown").outcome is CaseOutcome.unknown


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_case_version", True),
        ("reason", "\t\n"),
        ("reason", "x" * 501),
        ("reason", "Embedded\x00 character"),
        ("outcome", "invalid"),
    ],
)
def test_closure_rejects_invalid_action_fields(field, value):
    payload = {
        "resolution_id": uuid.uuid4(),
        "expected_case_version": 3,
        "reason": "Synthetic closure.",
        "outcome": "unknown",
    }
    payload[field] = value
    with pytest.raises(ValidationError) as caught:
        CaseClosureRequest.model_validate(payload)
    assert caught.value.errors()[0]["loc"] == (field,)
