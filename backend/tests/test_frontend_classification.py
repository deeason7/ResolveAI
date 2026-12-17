"""Classification presentation contracts, independent of a browser or Streamlit."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from tests.test_frontend_session import frontend as frontend
from tests.test_frontend_session import transport

spec = importlib.util.spec_from_file_location(
    "classification_presentation",
    Path(__file__).resolve().parents[2] / "frontend/classification.py",
)
presentation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(presentation)


def test_all_outcomes_have_distinct_labels_and_legacy_is_not_success():
    labels = [
        presentation.classification_label({"classification_outcome": outcome})
        for outcome in ["pending", "succeeded", "unavailable", "manual", "legacy_unknown"]
    ]
    assert len(set(labels)) == 5
    assert "unknown" in labels[-1]
    assert presentation.classification_label({}) == labels[-1]


def test_unavailable_unknown_values_are_not_assigned_normal_priority():
    case = {"classification_outcome": "unavailable", "urgency": None, "priority_score": None}
    assert "unknown" in presentation.classification_notice(case)
    assert "manual triage" in presentation.classification_notice(case)
    assert not presentation.can_generate(case)


def test_failed_reclassification_retains_explicit_stale_context():
    case = {
        "classification_outcome": "unavailable",
        "classification_stale": True,
        "urgency": 5,
        "priority_score": 0.9,
    }
    assert "stale" in presentation.classification_label(case)
    assert "Prior labels are preserved" in presentation.classification_notice(case)
    assert not presentation.can_generate(case)
    assert case["urgency"] == 5


def test_needs_triage_filter_matches_api_outcome_not_lifecycle():
    assert presentation.triage_filter("Needs triage") == {"classification_outcome": "unavailable"}
    assert presentation.triage_filter("All outcomes") == {}
    assert presentation.triage_filter("Pending classification") == {
        "classification_outcome": "pending"
    }


@pytest.mark.parametrize("outcome", ["succeeded", "manual", "legacy_unknown"])
def test_current_available_labels_allow_drafting(outcome):
    assert presentation.can_generate({"classification_outcome": outcome, "urgency": 2})


def test_successful_fallback_has_explicit_source():
    case = {
        "classification_outcome": "succeeded",
        "classification_source": "groq",
        "classification_was_fallback": True,
    }
    assert presentation.classification_notice(case) == "Label source: groq (fallback provider)."


def test_manual_triage_controls_require_staff_and_an_editable_versioned_case():
    case = {"status": "needs_review", "case_version": 3}
    for role in ("analyst", "admin"):
        assert presentation.can_manually_triage(case, role=role, demo=False)
        assert not presentation.can_manually_triage(case, role=role, demo=True)
    for role in ("viewer", None):
        assert not presentation.can_manually_triage(case, role=role, demo=False)
    for status in ("draft_ready", "response_approved", "resolved"):
        assert not presentation.can_manually_triage(
            {**case, "status": status}, role="admin", demo=False
        )
    for version in (None, 0, True):
        assert not presentation.can_manually_triage(
            {**case, "case_version": version}, role="admin", demo=False
        )


def test_manual_triage_reruns_keep_displayed_values_until_reload():
    state = {}
    first = {"id": "case", "case_version": 2, "sentiment": "negative", "urgency": None}
    snapshot = presentation.displayed_triage(state, first)
    updated = {**first, "case_version": 3, "sentiment": "neutral", "urgency": 2}

    assert presentation.displayed_triage(state, updated) == snapshot
    assert snapshot["case_version"] == 2
    assert snapshot["sentiment"] == "negative"
    assert snapshot["intent"] is None
    assert snapshot["urgency"] is None

    reloaded = presentation.displayed_triage(state, updated, reload=True)
    assert reloaded["case_version"] == 3
    assert reloaded["sentiment"] == "neutral"
    assert reloaded["urgency"] == 2
    assert presentation.displayed_triage(state, {"id": "other", "case_version": 1})["id"] == "other"


def test_manual_classification_patch_keeps_displayed_identity_on_conflict(frontend, monkeypatch):
    module, state = frontend
    snapshot = presentation.displayed_triage(state, {"id": "case", "case_version": 2})
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(409, json={"detail": "The case changed. Reload the case."})

    transport(module, monkeypatch, handler)
    payload = {
        "expected_case_version": snapshot["case_version"],
        "sentiment": "negative",
        "intent": "dispute_resolution",
        "urgency": 4,
        "reason": "The consumer disputes a report entry.",
    }
    with pytest.raises(module.ApiError, match="Reload the case"):
        module.save_manual_classification("case", **payload)

    assert len(requests) == 1
    assert requests[0].method == "PATCH"
    assert requests[0].url.path == "/api/v1/complaints/case/classification"
    assert json.loads(requests[0].content) == {**payload, "expected_case_version": 2}
    assert state[presentation.TRIAGE_SNAPSHOT_KEY] == snapshot

    module.clear_session()
    assert presentation.TRIAGE_SNAPSHOT_KEY not in state
