"""Intake authorization and input normalization before API submission."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "intake_presentation", Path(__file__).resolve().parents[2] / "frontend/intake.py"
)
intake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(intake)


def test_intake_controls_are_available_to_staff_only():
    assert intake.can_submit_complaint("analyst", demo=False)
    assert intake.can_submit_complaint("admin", demo=False)
    assert not intake.can_submit_complaint("viewer", demo=False)
    assert not intake.can_submit_complaint(None, demo=False)
    assert not intake.can_submit_complaint("analyst", demo=True)


def test_equivalent_form_values_prepare_the_same_request():
    details = {"company": " Example Credit ", "issue": "  ", "state": " ca"}
    normalized = {"company": "Example Credit", "state": "CA"}
    assert intake.complaint_payload("  Synthetic fee dispute.\n", details) == {
        "narrative": "Synthetic fee dispute.",
        **normalized,
    }
    assert intake.complaint_payload("Synthetic fee dispute.", details) == intake.complaint_payload(
        "Synthetic fee dispute.", normalized
    )


@pytest.mark.parametrize("state", ("C1", "ÑY", "X", "USA"))
def test_invalid_state_code_fails_before_submission(state):
    with pytest.raises(ValueError, match="two-letter state code"):
        intake.complaint_payload("Synthetic fee dispute.", {"state": state})


def test_empty_narrative_fails_before_submission():
    with pytest.raises(ValueError, match="at least 10 characters"):
        intake.complaint_payload("             ", {})
