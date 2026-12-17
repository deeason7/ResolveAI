"""Manual editing preserves the text that a reviewer later approves."""

import uuid

import pytest
from pydantic import ValidationError

from app.schemas.resolution import ApproveRequest, ManualDraftRequest, RejectRequest


def test_manual_draft_preserves_exact_text_and_trims_the_reason():
    text = "  Preserve this exact response — café.\r\n\r\n"
    draft = ManualDraftRequest(
        expected_case_version=1,
        base_resolution_id=None,
        draft_text=text,
        reason="  Reviewed the submitted documents.  ",
    )
    assert draft.draft_text.encode("utf-8") == text.encode("utf-8")
    assert draft.reason == "Reviewed the submitted documents."


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_case_version", True),
        ("draft_text", "\t\n "),
        ("draft_text", "Contains a \x00 character"),
        ("draft_text", "x" * 20_001),
        ("reason", " "),
        ("reason", "x" * 501),
    ],
)
def test_manual_draft_rejects_invalid_fields(field, value):
    payload = {
        "expected_case_version": 1,
        "base_resolution_id": None,
        "draft_text": "Synthetic response.",
        "reason": "Reviewed the submitted documents.",
    }
    payload[field] = value
    with pytest.raises(ValidationError) as caught:
        ManualDraftRequest.model_validate(payload)
    assert caught.value.errors()[0]["loc"] == (field,)


def test_manual_draft_requires_an_explicit_base_even_when_creating_a_first_revision():
    with pytest.raises(ValidationError) as caught:
        ManualDraftRequest(
            expected_case_version=1,
            draft_text="Synthetic response.",
            reason="Reviewed the submitted documents.",
        )
    assert caught.value.errors()[0]["loc"] == ("base_resolution_id",)


def test_manual_confirmation_is_explicit_and_does_not_change_rejection_fingerprints():
    identity = {"resolution_id": uuid.uuid4(), "expected_case_version": 1}
    feedback = "Include a specific next step."
    assert ApproveRequest(**identity).confirm_manual_review is False
    with pytest.raises(ValidationError):
        ApproveRequest(**identity, confirm_manual_review="yes")
    rejected = RejectRequest(**identity, feedback=feedback)
    assert rejected.model_dump() == {**identity, "feedback": feedback}
