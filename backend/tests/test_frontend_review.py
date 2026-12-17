"""Review snapshot and HTTP contracts without a running browser."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.test_frontend_session import frontend as frontend
from tests.test_frontend_session import transport

spec = importlib.util.spec_from_file_location(
    "review_presentation", Path(__file__).resolve().parents[2] / "frontend/review.py"
)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_rerun_keeps_displayed_text_and_identity_until_explicit_reload():
    state, fetched = {}, []

    def fetch(case):
        fetched.append(case)
        return {
            "id": f"draft-{len(fetched)}",
            "complaint_id": case,
            "case_version": len(fetched),
            "draft_text": f"saved text {len(fetched)}",
        }

    first = review.displayed_draft(state, "case", fetch)
    assert review.displayed_draft(state, "case", fetch) == first
    assert fetched == ["case"]
    first["draft_text"] = "unsaved edit"
    assert review.displayed_draft(state, "case", fetch)["draft_text"] == "saved text 1"
    refreshed = review.displayed_draft(state, "case", fetch, reload=True)
    assert refreshed["draft_text"] == "saved text 2"
    assert review.review_identity(refreshed) == {
        "resolution_id": "draft-2",
        "expected_case_version": 2,
    }
    assert review.displayed_draft(state, "other-case", fetch)["complaint_id"] == "other-case"


@pytest.mark.parametrize(
    "draft", [{}, {"id": "x"}, {"id": "x", "case_version": True}, {"id": "x", "case_version": 0}]
)
def test_missing_or_invalid_identity_disables_review(draft):
    assert review.review_identity(draft) is None


def test_manual_draft_identity_binds_current_case_and_displayed_base():
    case = {"id": "case", "case_version": 7}
    draft = {"id": "shown-draft", "complaint_id": "case", "case_version": 7}
    assert review.manual_draft_identity(case, None) == {
        "base_resolution_id": None,
        "expected_case_version": 7,
    }
    assert review.manual_draft_identity(case, draft) == {
        "base_resolution_id": "shown-draft",
        "expected_case_version": 7,
    }
    assert review.manual_draft_identity({**case, "case_version": 8}, draft) is None
    assert review.manual_draft_identity({**case, "id": "other-case"}, draft) is None


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_api_sends_displayed_identity_and_does_not_retry_conflicts(frontend, monkeypatch, action):
    module, state = frontend
    state[module._USER_KEY] = {"role": "analyst"}
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(409, json={"detail": "Case changed"})

    transport(module, monkeypatch, handler)
    args = {"resolution_id": "shown-draft", "expected_case_version": 7}
    with pytest.raises(module.ApiError) as caught:
        if action == "approve":
            module.approve_resolution("case", **args)
        else:
            module.reject_resolution("case", "Please revise this", **args)
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert body["resolution_id"] == "shown-draft"
    assert body["expected_case_version"] == 7
    assert "Reload" in review.review_error(caught.value)


def test_manual_review_and_export_send_exact_saved_identity_and_text(frontend, monkeypatch):
    module, _ = frontend
    requests = []
    text = "\n A response with café and a final newline.\n"

    def handler(request):
        requests.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/export"):
            return httpx.Response(
                200,
                content=text.encode("utf-8"),
                headers={"content-type": "text/plain; charset=utf-8"},
            )
        return httpx.Response(200, json={"id": "draft"})

    transport(module, monkeypatch, handler)
    module.save_manual_resolution(
        "case",
        expected_case_version=7,
        base_resolution_id=None,
        draft_text=text,
        reason="Correction",
    )
    module.approve_resolution(
        "case", resolution_id="draft", expected_case_version=8, confirm_manual_review=True
    )
    assert module.export_resolution(
        "case", resolution_id="draft", expected_case_version=9
    ) == text.encode("utf-8")
    assert requests == [
        (
            "/api/v1/resolutions/case/manual",
            {
                "expected_case_version": 7,
                "base_resolution_id": None,
                "draft_text": text,
                "reason": "Correction",
            },
        ),
        (
            "/api/v1/resolutions/case/approve",
            {"resolution_id": "draft", "expected_case_version": 8, "confirm_manual_review": True},
        ),
        ("/api/v1/resolutions/case/export", {"resolution_id": "draft", "expected_case_version": 9}),
    ]


def test_export_rejects_unexpected_success_response_format(frontend, monkeypatch):
    module, _ = frontend
    transport(
        module, monkeypatch, lambda _request: httpx.Response(200, json={"unexpected": "json"})
    )
    with pytest.raises(module.ApiError, match="invalid response export"):
        module.export_resolution("case", resolution_id="draft", expected_case_version=9)


def test_approval_label_does_not_claim_delivery_and_logout_clears_snapshot(frontend):
    module, state = frontend
    assert "unrecorded" in review.case_status_label("response_approved")
    assert "unknown" in review.case_status_label("resolved")
    state[review.SNAPSHOT_KEY] = {"draft_text": "saved text"}
    state[review.EDITOR_KEY] = {"draft_text": "unsaved edit"}
    state[review.EXPORT_KEY] = {"content": b"saved text"}
    module.clear_session()
    assert review.SNAPSHOT_KEY not in state
    assert review.EDITOR_KEY not in state
    assert review.EXPORT_KEY not in state
    assert (
        review.review_error(SimpleNamespace(status_code=503, detail="Unavailable")) == "Unavailable"
    )


def test_cached_old_draft_is_not_presented_as_the_approved_response():
    case = {"status": "response_approved"}
    assert "Reload" in review.approval_notice(case, {"review_action": None})
    assert "This saved response is approved" in review.approval_notice(
        case, {"review_action": "approved"}
    )
    assert "unverified" in review.approval_notice({"status": "resolved"}, {})
