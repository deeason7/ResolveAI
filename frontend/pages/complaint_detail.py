"""
Complaint Detail — the full story of one complaint.

The detail page shows classification, optional public reports, and the
saved draft with its recorded automated checks and human review status.
"""

from __future__ import annotations

from difflib import unified_diff

import pandas as pd
import streamlit as st

import api_client
import tour
from api_client import ApiError
from classification import (
    TRIAGE_SNAPSHOT_KEY,
    can_generate,
    can_manually_triage,
    classification_label,
    classification_notice,
    displayed_triage,
)
from freshness import refresh_control
from review import (
    CHECK_LABELS,
    EDITOR_KEY,
    EXPORT_KEY,
    SNAPSHOT_KEY,
    approval_notice,
    case_status_label,
    displayed_draft,
    export_sources,
    generated_draft_approvable,
    manual_draft_identity,
    recorded_checks,
    review_error,
    review_identity,
)
from theme import SENTIMENT_BADGES

HANDOFF_KEY = "detail_complaint_id"
ID_INPUT_KEY = "detail_id_input"

CHECK_ICONS = {
    "passed": "✅",
    "failed": "❌",
    "skipped": "⏭️",
    "unavailable": "⚠️",
    "unknown": "❔",
}
TRIAGE_SENTIMENTS = ("neutral", "negative", "extreme_negative")
TRIAGE_INTENTS = (
    "information_request",
    "dispute_resolution",
    "account_action",
    "fraud_report",
    "regulatory_complaint",
)
TRIAGE_URGENCIES = (1, 2, 3, 4, 5)
CASE_OUTCOMES = {
    "remediated": "Remediated",
    "no_remediation": "No remediation",
    "unknown": "Unknown",
}


def _open_complaint(complaint_id: str) -> None:
    st.session_state[HANDOFF_KEY] = complaint_id
    st.rerun()


def _header(c: dict) -> None:
    st.subheader(f"{c['company'] or 'Unknown company'} — {c['product'] or 'no product'}")
    received = (c["date_received"] or c["created_at"])[:10]
    st.caption(f"`{c['id']}` · received {received} · issue: {c['issue'] or 'n/a'}")
    st.caption(classification_label(c))
    if c.get("classification_outcome") == "unavailable":
        st.warning(classification_notice(c))
    else:
        st.info(classification_notice(c))

    chips = st.columns(4)
    chips[0].metric("Sentiment", SENTIMENT_BADGES.get(c["sentiment"], "⚪ n/a"))
    chips[1].metric("Intent", c["intent"] or "n/a")
    urgency_label = "Prior urgency (stale)" if c.get("classification_stale") else "Urgency"
    chips[2].metric(urgency_label, f"{c['urgency']} / 5" if c["urgency"] else "Unknown")
    chips[3].metric(
        "Status",
        case_status_label(
            c["status"], delivered_at=c.get("response_delivered_at"), closed_at=c.get("closed_at")
        ),
    )


def _narrative_panel(c: dict) -> None:
    left, right = st.columns([2, 1])
    with left:
        st.markdown("**Narrative**")
        # st.text, not st.markdown: narratives are user prose full of $ signs
        # and stray symbols that markdown would happily turn into LaTeX.
        with st.container(height=380, border=True):
            st.text(c["narrative"])
    with right:
        label = (
            "Prior classification (stale)" if c.get("classification_stale") else "Classification"
        )
        st.markdown(f"**{label}**")
        with st.container(border=True):
            st.write(
                f"Priority score: `{c['priority_score']:.2f}`"
                if c["priority_score"] is not None
                else "Priority score: unknown"
            )
            st.write(f"State: `{c['state'] or 'n/a'}`")
            st.write(f"Sub-product: {c['sub_product'] or 'n/a'}")
            st.write(f"Sub-issue: {c['sub_issue'] or 'n/a'}")
        if c["company_response"]:
            with st.expander("Historical company response (CFPB record)"):
                st.text(c["company_response"])


def _manual_triage_panel(c: dict) -> None:
    role = (api_client.current_user() or {}).get("role")
    if not can_manually_triage(c, role=role, demo=api_client.is_demo()):
        st.session_state.pop(TRIAGE_SNAPSHOT_KEY, None)
        return

    with st.expander(
        "Manual triage", expanded=c["classification_outcome"] in {"pending", "unavailable"}
    ):
        reload = st.button("Reload triage labels", key=f"reload_triage_{c['id']}")
        snapshot = displayed_triage(st.session_state, c, reload=reload)
        version = snapshot["case_version"]
        if version != c["case_version"]:
            st.warning("This case changed. Reload triage labels before saving your classification.")
            return

        with st.form(f"manual_triage_{c['id']}_{version}"):
            columns = st.columns(3)
            labels = {}
            for column, (field, options) in zip(
                columns,
                (
                    ("sentiment", TRIAGE_SENTIMENTS),
                    ("intent", TRIAGE_INTENTS),
                    ("urgency", TRIAGE_URGENCIES),
                ),
                strict=True,
            ):
                value = snapshot[field]
                labels[field] = column.selectbox(
                    field.capitalize(),
                    options,
                    index=options.index(value) if value in options else None,
                    format_func=lambda label: str(label).replace("_", " ").capitalize(),
                    help="1 is informational. 5 is acute." if field == "urgency" else None,
                )
            reason = st.text_area(
                "Reason for classification", max_chars=500, help="Saved in the audit history."
            )
            submitted = st.form_submit_button("Save classification")

        if not submitted:
            return
        reason = reason.strip()
        if None in labels.values() or not reason:
            st.error("Choose a sentiment, intent, and urgency, and enter a reason.")
            return

        try:
            api_client.save_manual_classification(
                c["id"], expected_case_version=version, reason=reason, **labels
            )
        except ApiError as exc:
            if exc.status_code == 401:
                raise
            if exc.status_code == 409:
                st.warning(exc.detail)
            else:
                st.error(exc.detail)
        else:
            st.session_state.pop(TRIAGE_SNAPSHOT_KEY, None)
            st.session_state.pop(SNAPSHOT_KEY, None)
            st.toast("Manual classification saved.")
            st.rerun()


def _similar_panel(c: dict) -> None:
    st.subheader("Similar complaints")
    same_product = st.toggle(
        "Same product only",
        value=False,
        help="Restrict the vector search to complaints about the same product",
    )
    product = c["product"] if same_product and c["product"] else None
    lookup = (c["id"], product)
    if refresh_control("Refresh matches", "Similar reports"):
        api_client.similar_complaints.clear(c["id"], limit=5, product=product)
        st.session_state.pop("failed_lookup", None)
    # Saving or editing a response reruns the whole page. Do not repeat
    # an unavailable, optional lookup on every interaction.
    if st.session_state.get("failed_lookup") == lookup:
        st.warning("Similarity search is temporarily unavailable. Select Refresh matches to retry.")
        return
    st.session_state.pop("failed_lookup", None)
    try:
        with st.spinner("Searching nearest narratives…"):
            response = api_client.similar_complaints(c["id"], limit=5, product=product)
    except ApiError as exc:
        if exc.status_code in {0, 429, 500, 502, 503, 504}:
            st.session_state["failed_lookup"] = lookup
            st.warning(
                "Similarity search is temporarily unavailable. Select Refresh matches to retry."
            )
            return
        raise

    if response.get("scope") != "earlier_public":
        st.info("This API version cannot verify earlier public reports. Matches are hidden.")
        return
    hits = response["items"]
    st.caption(
        "Only public complaints received on an earlier day are shown. "
        "A response category gives no evidence of the consumer's outcome."
    )
    if not hits:
        st.info("No eligible match in the search results.")
        return
    for hit in hits:
        with st.container(border=True):
            head, opener = st.columns([5, 1])
            head.markdown(
                f"**{hit['similarity_score']:.2f}** · "
                f"{hit['company'] or 'Unknown'} — {hit['product'] or 'no product'} · "
                f"{SENTIMENT_BADGES.get(hit['sentiment'], '⚪ n/a')} · `{hit['status']}`"
            )
            if opener.button("Open", key=f"open_{hit['id']}", width="stretch"):
                _open_complaint(hit["id"])
            st.caption(f"Received {hit['date_received'][:10]}")
            st.text(hit["narrative_preview"])
            if hit["company_response"]:
                st.text(f"Reported response category · {hit['company_response']}")


def _generate_button(c: dict) -> None:
    if st.button(
        "⚙️ Generate resolution",
        type="primary",
        disabled=not can_generate(c),
        help="Complete classification or manual triage before drafting.",
    ):
        try:
            api_client.generate_resolution(c["id"])
        except ApiError as exc:
            if exc.status_code == 409:
                st.warning(exc.detail)
            else:
                st.error(exc.detail)
        else:
            st.success("Resolution queued — the agent is on it. Refresh in a moment.")


def _guardrail_strip(res: dict) -> None:
    checks = recorded_checks(res)
    cols = st.columns(len(CHECK_LABELS))
    for col, (layer, label) in zip(cols, CHECK_LABELS.items(), strict=True):
        result = checks[layer]
        col.markdown(f"**{label}**")
        col.write(f"{CHECK_ICONS[result]} {result.capitalize()}")
    if "unknown" in checks.values():
        st.caption("This revision lacks a complete record of which checks ran.")
    st.caption(
        "Source matching compares the supplied ID, edition, excerpt and visible label. "
        "A reviewer must check the full source, current law and applicability."
    )
    sources = (res.get("guardrail_checks") or {}).get("sources") or []
    for source in sources:
        citation = source["citation"]
        with st.expander(f"Historical reference · {citation['label']}"):
            st.text(source["scope"])
            st.text(citation["excerpt"])
            st.text(source["url"])
            st.caption(
                f"{citation['source_id']} · text checked {source['text_checked_on']} · "
                f"effective date {source.get('effective_date') or 'unverified'}"
            )
    if res["guardrail_notes"]:
        st.text(res["guardrail_notes"])
    if res["guardrail_violations"]:
        with st.expander(f"Violations ({len(res['guardrail_violations'])})"):
            st.dataframe(
                pd.DataFrame(res["guardrail_violations"])[["layer", "code", "message"]],
                hide_index=True,
                width="stretch",
            )


def _reasoning(res: dict) -> None:
    if not res["reasoning_summary"]:
        return
    with st.expander("Drafting steps"):
        st.text(res["reasoning_summary"])


def _manual_response_editor(c: dict, res: dict | None) -> bool:
    identity = manual_draft_identity(c, res)
    editor = st.session_state.get(EDITOR_KEY)
    if editor is not None and editor["complaint_id"] != c["id"]:
        st.session_state.pop(EDITOR_KEY)
        editor = None
    if editor is None:
        label = "Edit as new revision" if res is not None else "Write a response"
        if not st.button(label, disabled=identity is None):
            return False
        editor = {
            "complaint_id": c["id"],
            "identity": identity,
            "draft_text": res["draft_text"] if res else "",
        }
        st.session_state[EDITOR_KEY] = editor

    stale = editor["identity"] != identity
    if stale:
        st.warning(
            "This case changed. Copy any edits you want to keep, then discard the editor "
            "and reload the current draft."
        )
    if st.button("Discard edits"):
        st.session_state.pop(EDITOR_KEY, None)
        st.rerun()

    case_version = editor["identity"]["expected_case_version"]
    with st.form(f"manual_response_{c['id']}_{case_version}"):
        draft_text = st.text_area(
            "Response text", value=editor["draft_text"], height=240, max_chars=20_000
        )
        reason = st.text_input("Reason for this revision", max_chars=500)
        submitted = st.form_submit_button("Save response revision", disabled=stale)

    if submitted and not stale:
        if not draft_text.strip() or not reason.strip():
            st.error("Enter the response text and a reason for this revision.")
        else:
            try:
                saved = api_client.save_manual_resolution(
                    c["id"], **editor["identity"], draft_text=draft_text, reason=reason.strip()
                )
            except ApiError as exc:
                if exc.status_code == 401:
                    raise
                st.warning(review_error(exc))
            else:
                st.session_state.pop(EDITOR_KEY, None)
                st.session_state[SNAPSHOT_KEY] = saved
                st.toast(f"Saved response v{saved['version']} for review.")
                st.rerun()
    return True


def _review_actions(res: dict, *, current: bool) -> None:
    identity = review_identity(res)
    disabled = not current or identity is None or res.get("review_action") is not None
    manual = res.get("author_id") is not None
    if manual:
        confirmed = st.checkbox(
            "I reviewed this exact saved response and approve it without automated checks.",
            key=f"confirm_manual_{res['id']}_{res['case_version']}",
            disabled=disabled,
        )
    else:
        confirmed = False
    if st.button(
        f"Approve response v{res['version']}",
        type="primary",
        disabled=disabled or (not confirmed if manual else not generated_draft_approvable(res)),
    ):
        try:
            manual_confirmation = {"confirm_manual_review": True} if manual else {}
            outcome = api_client.approve_resolution(
                res["complaint_id"], **identity, **manual_confirmation
            )
        except ApiError as exc:
            if exc.status_code == 401:
                raise
            st.warning(review_error(exc))
        else:
            st.session_state.pop(SNAPSHOT_KEY, None)
            st.toast(
                f"Response v{outcome['version']} approved. Delivery and outcome are unrecorded."
            )
            st.rerun()

    if manual:
        return
    with st.popover("❌ Reject…", disabled=disabled):
        with st.form("reject_form", border=False):
            feedback = st.text_area(
                "What's wrong, and what must the next draft fix?",
                placeholder="e.g. The draft promises a refund we cannot commit to…",
            )
            if st.form_submit_button("Reject and regenerate", disabled=disabled):
                if len(feedback.strip()) < 10:
                    st.error("Give the agent at least a sentence of feedback.")
                else:
                    try:
                        api_client.reject_resolution(
                            res["complaint_id"], feedback.strip(), **identity
                        )
                    except ApiError as exc:
                        if exc.status_code == 401:
                            raise
                        st.warning(review_error(exc))
                    else:
                        st.session_state.pop(SNAPSHOT_KEY, None)
                        st.toast("Rejected — regeneration queued with your feedback.")
                        st.rerun()


def _approved_export(c: dict, res: dict, *, current: bool) -> None:
    identity = review_identity(res)
    if not current or identity is None or res.get("review_action") != "approved":
        st.session_state.pop(EXPORT_KEY, None)
        return

    export_identity = (c["id"], identity["resolution_id"], identity["expected_case_version"])
    prepared = st.session_state.get(EXPORT_KEY)
    if prepared and prepared["identity"] != export_identity:
        st.session_state.pop(EXPORT_KEY)
        prepared = None

    if st.button(f"Prepare export of v{res['version']}"):
        st.session_state.pop(EXPORT_KEY, None)
        prepared = None
        try:
            content = api_client.export_resolution(c["id"], **identity)
        except ApiError as exc:
            if exc.status_code == 401:
                raise
            st.warning(review_error(exc))
        else:
            if content != res["draft_text"].encode("utf-8"):
                st.error(
                    "The export differs from the displayed approved revision. Reload the draft."
                )
            else:
                prepared = {"identity": export_identity, "content": content}
                st.session_state[EXPORT_KEY] = prepared

    if prepared is not None:
        st.caption(f"Export of v{res['version']} recorded in the audit history.")
        st.download_button(
            f"Download approved response v{res['version']}",
            prepared["content"],
            file_name=f"response-v{res['version']}.txt",
            mime="text/plain",
        )
        references = export_sources(res, prepared["content"])
        if references:
            st.download_button(
                "Download reference record for staff",
                references,
                file_name=f"response-v{res['version']}-sources.json",
                mime="application/json",
            )


def _case_completion(c: dict, res: dict, *, can_record: bool) -> None:
    if c["status"] != "response_approved":
        return
    st.markdown("**Case outcome**")
    if c.get("closed_at"):
        st.write(f"Closed · {CASE_OUTCOMES.get(c.get('outcome'), 'Unknown')}")
        st.caption(f"Closed {c['closed_at']} UTC")
        return

    delivered = c.get("response_delivered_at")
    if delivered:
        st.write("Awaiting outcome after simulated delivery")
        st.caption(f"Simulation recorded {delivered} UTC")
    else:
        st.write("Awaiting delivery simulation")
    identity = review_identity(res)
    if not can_record or identity is None or res.get("review_action") != "approved":
        return

    with st.form(f"case_completion_{c['id']}_{c['case_version']}"):
        outcome = None
        if delivered:
            outcome = st.selectbox(
                "Outcome", list(CASE_OUTCOMES), index=None, format_func=CASE_OUTCOMES.__getitem__
            )
        reason = st.text_input(
            "Reason for closure" if delivered else "Reason for delivery simulation", max_chars=500
        )
        submitted = st.form_submit_button(
            "Close case" if delivered else "Record simulated delivery"
        )
    if not submitted:
        return
    if not reason.strip() or (delivered and outcome is None):
        st.error(
            "Enter a reason and select an outcome."
            if delivered
            else "Enter a reason for the simulation."
        )
        return
    try:
        if delivered:
            api_client.close_case(c["id"], **identity, outcome=outcome, reason=reason.strip())
        else:
            api_client.simulate_delivery(c["id"], **identity, reason=reason.strip())
    except ApiError as exc:
        if exc.status_code == 401:
            raise
        st.warning(exc.detail)
    else:
        st.session_state.pop(SNAPSHOT_KEY, None)
        st.session_state.pop(EXPORT_KEY, None)
        st.toast("Case closed." if delivered else "Simulated delivery recorded.")
        st.rerun()


def _revision_history(c: dict, res: dict) -> None:
    revisions = api_client.list_revisions(c["id"])
    if len(revisions) < 2:
        return
    with st.expander(f"Revision history ({len(revisions)})"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Revision": revision["version"],
                    "Source": "Staff" if revision.get("author_id") else "Generated",
                    "Review": (revision.get("review_action") or "Saved").capitalize(),
                    "Saved at": revision["created_at"],
                }
                for revision in revisions
            ),
            hide_index=True,
            width="stretch",
        )
        comparison = {
            revision["version"]: revision for revision in revisions if revision["id"] != res["id"]
        }
        selected = st.selectbox(
            f"Compare with displayed v{res['version']}",
            list(comparison),
            format_func=lambda version: f"v{version}",
        )
        other = comparison[selected]
        changes = "\n".join(
            unified_diff(
                other["draft_text"].splitlines(),
                res["draft_text"].splitlines(),
                fromfile=f"v{selected}",
                tofile=f"displayed v{res['version']}",
                lineterm="",
            )
        )
        if changes:
            st.code(changes, language="diff")
        elif other["draft_text"] == res["draft_text"]:
            st.caption("The saved text is identical in these revisions.")
        else:
            st.caption("These revisions differ in line endings or a final newline.")


def _resolution_panel(c: dict) -> None:
    st.subheader("Resolution")
    role = (api_client.current_user() or {}).get("role")
    staff = role in {"analyst", "admin"} and not api_client.is_demo()
    terminal = c["status"] in {"resolved", "response_approved"} or c.get(
        "legacy_approval_outcome_unknown", False
    )
    if not staff or terminal:
        st.session_state.pop(EDITOR_KEY, None)
    if not staff or c["status"] != "response_approved":
        st.session_state.pop(EXPORT_KEY, None)

    try:
        reload = st.button("Reload current draft", key=f"reload_draft_{c['id']}")
        res = displayed_draft(st.session_state, c["id"], api_client.get_resolution, reload=reload)
    except ApiError as exc:
        if exc.status_code != 404:
            raise
        st.session_state.pop(SNAPSHOT_KEY, None)
        st.session_state.pop(EXPORT_KEY, None)
        st.info("No response draft yet.")
        if staff and not terminal and not _manual_response_editor(c, None):
            _generate_button(c)
        return

    displayed = manual_draft_identity(c, res) is not None
    revision = c.get("input_revision")
    current = displayed and type(revision) is int and revision == res.get("input_revision")
    manual = res.get("author_id") is not None
    st.markdown(f"**Saved response v{res['version']}**")
    if manual:
        st.caption("Staff-authored response. Automated checks were skipped.")
        st.text(f"Reason: {res['author_reason']}")
    else:
        st.caption(f"Recorded automated verdict · {res['guardrail_status']}")
        _guardrail_strip(res)
        _reasoning(res)

    with st.container(border=True):
        st.text(res["draft_text"])
    if res.get("legacy_provenance"):
        st.caption("The original inputs for this older draft are unknown.")

    if not displayed:
        st.warning("The case changed. Reload the current draft before taking an action.")
    elif not current:
        st.warning("This draft uses earlier case inputs. A new revision is required before review.")
    if terminal:
        notice = approval_notice(c, res)
        if notice:
            st.info(notice)
        if staff and c["status"] == "response_approved":
            _approved_export(c, res, current=current)
        _case_completion(c, res, can_record=staff and current)
    elif staff and not _manual_response_editor(c, res):
        st.caption("Approval records the exact saved text above.")
        _review_actions(res, current=current)
        if (
            current
            and not manual
            and res.get("review_action") == "rejected"
            and c["status"] == "needs_review"
        ):
            _generate_button(c)

    _revision_history(c, res)


st.title("🔍 Complaint Detail")
tour.render("complaint_detail")

handoff = st.session_state.pop(HANDOFF_KEY, None)
if handoff:
    st.session_state[ID_INPUT_KEY] = handoff
complaint_id = st.text_input(
    "Complaint ID", key=ID_INPUT_KEY, placeholder="Paste a complaint UUID…"
)

if not complaint_id:
    st.info(
        "Open a complaint from the Triage Queue, paste its ID or load an example to inspect "
        "classification, similar reports and any saved response."
    )
    if st.button("🎲 Load an example complaint", type="primary"):
        try:
            items = api_client.triage_queue().get("items", [])
        except ApiError as exc:
            st.error(f"Couldn't load an example: {exc.detail}")
        else:
            if items:
                _open_complaint(items[0]["id"])
            else:
                st.warning("No classified complaints yet — run a batch from ⚙️ Workspace first.")
    st.stop()

try:
    try:
        complaint = api_client.get_complaint(complaint_id.strip())
    except ApiError as exc:
        if exc.status_code in (404, 422):
            st.error("No complaint with that ID.")
            st.stop()
        raise

    _header(complaint)
    _narrative_panel(complaint)
    _manual_triage_panel(complaint)
    st.divider()
    _similar_panel(complaint)
    st.divider()
    _resolution_panel(complaint)
except ApiError as exc:
    if exc.status_code == 401:
        st.warning("Session expired — please sign in again.")
        st.rerun()
    st.error(f"Could not load the complaint: {exc.detail}")
