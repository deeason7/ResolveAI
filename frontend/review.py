"""Keep a displayed saved draft stable across UI reruns and review submissions."""

import hashlib
import json
from copy import deepcopy

SNAPSHOT_KEY = "review_draft_snapshot"
EDITOR_KEY = "manual_response_editor"
EXPORT_KEY = "prepared_response_export"


CHECK_LABELS = {
    "structural": "Structure",
    "content_safety": "Content patterns",
    "regulatory_accuracy": "Source match",
    "tone": "Tone",
}


def recorded_checks(draft):
    """An aggregate verdict cannot tell us which checks ran in older versions."""
    if draft.get("author_id"):
        return dict.fromkeys(CHECK_LABELS, "skipped")
    evidence = draft.get("guardrail_checks")
    states = dict.fromkeys(CHECK_LABELS, "unknown")
    if isinstance(evidence, dict):
        for layer in states:
            state = evidence.get(layer)
            if state in ("passed", "failed", "skipped", "unavailable"):
                states[layer] = state
        if states["regulatory_accuracy"] == "passed" and not evidence.get("sources"):
            states["regulatory_accuracy"] = "unknown"
    for violation in draft.get("guardrail_violations") or []:
        layer = violation.get("layer")
        if layer in states:
            states[layer] = (
                "unavailable" if violation.get("code") == "judge_unavailable" else "failed"
            )
    return states


def generated_draft_approvable(draft):
    """Mirror the server's legacy verdict contract and reject contradictory checks."""
    if draft.get("guardrail_status") != "passed" or draft.get("guardrail_violations"):
        return False
    if draft.get("guardrail_checks") is None:
        return True
    states = recorded_checks(draft)
    required = ("structural", "content_safety", "tone")
    return all(states[key] == "passed" for key in required) and states["regulatory_accuracy"] in {
        "skipped",
        "passed",
    }


def export_sources(draft, content):
    """A separate reviewer record bound to the exact prepared response bytes."""
    sources = (draft.get("guardrail_checks") or {}).get("sources")
    if not sources or draft.get("review_action") != "approved":
        return None
    if draft["draft_text"].encode("utf-8") != content:
        return None
    return json.dumps(
        {
            "resolution_id": draft["id"],
            "version": draft["version"],
            "draft_sha256": hashlib.sha256(content).hexdigest(),
            "sources": sources,
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


def displayed_draft(state, complaint_id, fetch, *, reload=False):
    cached = state.get(SNAPSHOT_KEY)
    if reload or cached is None or cached.get("complaint_id") != complaint_id:
        cached = deepcopy(fetch(complaint_id))
        state[SNAPSHOT_KEY] = cached
    return deepcopy(cached)


def review_identity(draft):
    version = draft.get("case_version")
    if not draft.get("id") or type(version) is not int or version < 1:
        return None
    return {"resolution_id": draft["id"], "expected_case_version": version}


def manual_draft_identity(case, draft):
    version = case.get("case_version")
    if type(version) is not int or version < 1:
        return None
    if draft is None:
        return {"base_resolution_id": None, "expected_case_version": version}
    identity = review_identity(draft)
    if (
        identity is None
        or draft.get("complaint_id") != case.get("id")
        or identity["expected_case_version"] != version
    ):
        return None
    return {"base_resolution_id": identity["resolution_id"], "expected_case_version": version}


def review_error(error):
    if error.status_code == 409:
        return (
            "This case changed. Reload the current draft, read it, then submit your decision again."
        )
    return error.detail


def case_status_label(status, *, delivered_at=None, closed_at=None):
    if status == "response_approved" and closed_at:
        return "Closed"
    if status == "response_approved" and delivered_at:
        return "Awaiting outcome"
    return {
        "response_approved": "Response approved — delivery and outcome unrecorded",
        "resolved": "Legacy approval — delivery and outcome unknown",
    }.get(status, status)


def approval_notice(case, draft):
    if case.get("status") == "resolved":
        return "This case has a legacy approval; the approved revision, delivery and outcome are unverified."
    if case.get("status") == "response_approved":
        if draft.get("review_action") == "approved":
            if case.get("response_delivered_at"):
                return "This saved response is approved."
            return "This saved response is approved. Delivery and outcome are unrecorded."
        return "This case has an approved response. Reload the current draft to inspect the recorded approval."
    return None
