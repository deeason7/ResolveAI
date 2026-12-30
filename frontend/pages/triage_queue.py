"""Find staff work by its next step, or browse the general queue as a viewer."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import streamlit as st

import api_client
import tour
from api_client import ApiError
from classification import (
    OUTCOME_LABELS,
    can_generate,
    classification_label,
    classification_notice,
    triage_filter,
)
from freshness import refresh_control
from review import case_status_label
from theme import SENTIMENT_BADGES

STATUS_OPTIONS = [
    "pending",
    "classified",
    "escalated",
    "agent_triggered",
    "draft_ready",
    "needs_review",
    "response_approved",
    "resolved",
]

PAGE_SIZES = [25, 50, 100]
WORK_VIEWS = {
    "Ready for staff": "ready",
    "Blocked": "blocked",
    "In progress": "processing",
    "Completed": "completed",
    "Legacy history": "history",
    "Public reports": "public",
}


def _key(value: object) -> str:
    return sha256(repr(value).encode()).hexdigest()[:20]


def _filters(staff: bool) -> dict:
    params = {}
    if staff:
        selection = st.selectbox("Work view", list(WORK_VIEWS))
        params["work_view"] = WORK_VIEWS[selection]
    outcome = st.selectbox(
        "Classification",
        [
            "All outcomes",
            "Needs triage",
            *[label for key, label in OUTCOME_LABELS.items() if key != "unavailable"],
        ],
    )
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.5, 1.5, 1])
    default_status = "Any status" if staff else "Default queue"
    status = c1.selectbox("Status", [default_status, *STATUS_OPTIONS])
    sentiment = c2.selectbox("Sentiment", ["any", "neutral", "negative", "extreme_negative"])
    urgency = c3.slider("Urgency", 1, 5, (1, 5))
    try:
        opts = api_client.facets()
    except ApiError as exc:
        if exc.status_code in {401, 403}:
            raise
        st.warning("Company and product filters are unavailable. Refresh to try again.")
        opts = {"products": [], "companies": []}  # filters degrade; the queue still loads
    product = c4.selectbox("Product", ["(any)", *opts["products"]])
    company = c4.selectbox("Company", ["(any)", *opts["companies"]])
    page_size = c5.selectbox("Rows", PAGE_SIZES, index=1)
    params["limit"] = page_size
    params.update(triage_filter(outcome))
    if status != default_status:
        params["status"] = status
    if sentiment != "any":
        params["sentiment"] = sentiment
    # An untouched (1, 5) slider means "no urgency filter" — sending it anyway
    # would also drop rows with no urgency assigned yet.
    if urgency != (1, 5):
        params["urgency_min"], params["urgency_max"] = urgency
    if product != "(any)":
        params["product"] = product
    if company != "(any)":
        params["company"] = company
    page = c5.number_input("Page", min_value=1, value=1, step=1, key=f"queue_page_{_key(params)}")
    params["offset"] = (page - 1) * page_size
    return params


def _queue_table(items: list[dict], view: str | None) -> int | None:
    df = pd.DataFrame(items)
    df["status"] = [
        case_status_label(
            item["status"],
            delivered_at=item.get("response_delivered_at"),
            closed_at=item.get("closed_at"),
        )
        for item in items
    ]
    df["classification"] = [classification_label(item) for item in items]
    df["sentiment"] = df["sentiment"].map(SENTIMENT_BADGES).fillna("⚪ n/a")
    df["received"] = pd.to_datetime(
        df["date_received"].fillna(df["created_at"]), format="mixed", utc=True
    )
    # A selection is a row number. Reset it if a rerun changes the displayed cases or their order.
    identity = [(row["id"], row.get("case_version"), row.get("work_reason")) for row in items]
    guidance = ["work_reason", "next_action"] if view else []
    table = df[
        [
            "priority_score",
            *guidance,
            "company",
            "product",
            "status",
            "urgency",
            "sentiment",
            "classification",
            "received",
            "narrative_preview",
        ]
    ]
    event = st.dataframe(
        table,
        key=f"queue_rows_{_key((view, identity))}",
        # Leave room for the horizontal scrollbar on short pages.
        height=min(430, 60 + 35 * len(items)),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "priority_score": st.column_config.ProgressColumn(
                "Priority", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "urgency": st.column_config.NumberColumn("Urgency", format="%d ⚡"),
            "work_reason": st.column_config.TextColumn("Reason", width="medium"),
            "next_action": st.column_config.TextColumn("Next step", width="medium"),
            "sentiment": "Sentiment",
            "classification": "Classification evidence",
            "company": "Company",
            "product": "Product",
            "status": "Status",
            "received": st.column_config.DatetimeColumn("Received", format="YYYY-MM-DD"),
            "narrative_preview": st.column_config.TextColumn("Preview", width="large"),
        },
    )
    rows = event.selection.rows
    return rows[0] if rows and 0 <= rows[0] < len(items) else None


def _action_panel(item: dict, view: str | None) -> None:
    with st.container(border=True):
        st.text(
            f"{item['company'] or 'Unknown company'} — {item['product'] or 'no product'} "
            f"· status {item['status']} · intent {item['intent'] or 'n/a'}"
        )
        st.text(item["narrative_preview"] + ("…" if len(item["narrative_preview"]) == 200 else ""))
        if view:
            st.write(f"{item['work_reason']} · {item['next_action']}")
        st.caption(classification_notice(item))

        opener, trigger, hint = st.columns([1, 1, 2])
        if opener.button("🔍 Open detail", key=f"open_{item['id']}", width="stretch"):
            st.session_state["detail_complaint_id"] = item["id"]
            st.switch_page("pages/complaint_detail.py")
        if (
            view == "ready"
            and item["status"] in {"classified", "escalated"}
            and trigger.button(
                "⚙️ Generate resolution",
                key=f"draft_{item['id']}_{item['case_version']}",
                type="primary",
                width="stretch",
                disabled=not can_generate(item),
                help="Complete classification or manual triage before drafting.",
            )
        ):
            try:
                api_client.generate_resolution(item["id"])
            except ApiError as exc:
                # 409s are the API being honest (already running / already
                # resolved / not classified yet) — show the reason, not a stack.
                if exc.status_code == 409:
                    st.warning(exc.detail)
                else:
                    st.error(exc.detail)
            else:
                st.success("Resolution queued — the agent is on it. Check back shortly.")
        hint.caption(f"Complaint `{item['id']}`")


st.title("📋 Triage Queue")
tour.render("triage_queue")

try:
    staff = (api_client.current_user() or {}).get("role") in {
        "analyst",
        "admin",
    } and not api_client.is_demo()
    if refresh_control("Refresh queue", "Company and product filters"):
        api_client.facets.clear()
    st.caption("Case rows reload on every interaction.")
    params = _filters(staff)
    data = api_client.triage_queue(**params)
    view = params.get("work_view")
    if view and data.get("work_view") != view:
        st.warning(
            "The API did not confirm this work view. Showing its general queue, which can mix "
            "staff work and public reports. Open a case to verify its status."
        )
        view = None
    if view and view != "public":
        counts = data["counts"]
        st.caption(
            " · ".join(
                f"{label} {counts[code]:,}" for label, code in WORK_VIEWS.items() if code in counts
            )
        )
    if view == "blocked":
        st.info(
            "Check the reason for each case. Verify uncertain sources before triage. "
            "If a provider is unavailable, you can continue manually."
        )
    elif view == "public":
        st.info(
            "Imported complaints provide historical context. Their priority does not establish active work."
        )
    elif view == "history":
        st.info("Earlier approvals have no confirmed delivery or outcome.")
    elif not staff:
        st.caption("Read-only queue. Results may include historical public reports.")

    if not data["items"]:
        if data["total"]:
            st.info(
                f"Only {data['total']:,} complaints match these filters. Select an earlier page."
            )
        elif view == "ready" and data["counts"]["blocked"]:
            st.info(
                "No matching cases are ready. Open Blocked for cases that need manual attention."
            )
        else:
            st.info("Queue is empty for these filters.")
    else:
        first = data["offset"] + 1
        last = data["offset"] + len(data["items"])
        st.caption(f"Showing {first:,}–{last:,} of {data['total']:,} complaints")
        selected = _queue_table(data["items"], view)
        if selected is not None:
            _action_panel(data["items"][selected], view)
        else:
            st.caption("Select a row to preview the case and open its details.")
except ApiError as exc:
    if exc.status_code == 401:
        st.warning("Session expired — please sign in again.")
        st.rerun()
    st.error(f"Could not load the queue: {exc.detail}")
