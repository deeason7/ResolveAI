"""Show recorded activity, estimated costs and available violation details.

Some attempts do not produce a log entry. Empty filters cannot establish
that a request succeeded or that an automated check ran.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import api_client
import tour
from api_client import ApiError
from freshness import refresh_control
from theme import PLOT_MARGIN, SENTIMENT_COLORS

WINDOW_DAYS = 90

PROVIDER_COLORS = {
    "ollama": "#2e7d32",  # local — green
    "groq": "#1565c0",  # cloud — blue
    "openai": "#6a1b9a",  # cloud — purple
    "none": "#c62828",  # deterministic fail-closed — red
}

GUARDRAIL_LAYERS = ["all", "structural", "content_safety", "regulatory_accuracy", "tone"]


def _summary_cards(costs: dict, routing: dict) -> None:
    by_provider: dict[str, int] = {}
    for item in routing["items"]:
        by_provider[item["provider"]] = by_provider.get(item["provider"], 0) + item["calls"]
    total = sum(by_provider.values())
    local = by_provider.get("ollama", 0)
    fail_closed = by_provider.get("none", 0)

    cards = st.columns(4)
    cards[0].metric(f"Estimated cost ({WINDOW_DAYS}d)", f"${costs['total_cost_usd']:.4f}")
    cards[1].metric("Logged calls", f"{costs['total_calls']:,}")
    cards[2].metric(
        "Local share",
        f"{(local / total * 100):.0f}%" if total else "n/a",
        help="Share of records labelled with the Ollama provider.",
    )
    cards[3].metric(
        "No provider result",
        f"{fail_closed:,}",
        help="Records labelled with provider none. An outage does not assign an urgency.",
    )


def _cost_chart(costs: dict) -> None:
    st.subheader("Estimated token costs")
    if not costs["points"]:
        st.info("No calls logged in this window.")
        return
    df = pd.DataFrame(costs["points"])
    fig = px.bar(
        df,
        x="day",
        y="cost_usd",
        color="provider",
        color_discrete_map=PROVIDER_COLORS,
        barmode="stack",
        hover_data=["calls", "prompt_tokens", "completion_tokens"],
    )
    daily = df.groupby("day", as_index=False)["cost_usd"].sum()
    daily["cumulative"] = daily["cost_usd"].cumsum()
    fig.add_scatter(
        x=daily["day"],
        y=daily["cumulative"],
        mode="lines+markers",
        name="cumulative",
        yaxis="y2",
        line={"color": "#555", "dash": "dot"},
    )
    fig.update_layout(
        margin=PLOT_MARGIN,
        height=340,
        xaxis_title=None,
        yaxis_title="daily $",
        yaxis2={"overlaying": "y", "side": "right", "showgrid": False, "title": "cumulative $"},
    )
    st.plotly_chart(fig, width="stretch")


def _routing_pie(routing: dict) -> None:
    st.subheader("Call routing")
    if not routing["items"]:
        st.info("No calls logged in this window.")
        return
    df = pd.DataFrame(routing["items"])
    df["slice"] = df.apply(
        lambda r: r["provider"] + (" (fallback)" if r["was_fallback"] else ""), axis=1
    )
    fig = px.pie(
        df,
        names="slice",
        values="calls",
        hole=0.45,
        color="provider",
        color_discrete_map=PROVIDER_COLORS,
    )
    fig.update_layout(margin=PLOT_MARGIN, height=320)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "A `none` record has no provider result. The fallback marker comes from the call log."
    )


def _latency_bars(latency: dict) -> None:
    st.subheader("Latency by operation")
    if not latency["items"]:
        st.info("No timed calls in this window.")
        return
    df = pd.DataFrame(latency["items"])
    melted = df.melt(
        id_vars=["operation", "calls"],
        value_vars=["p50_ms", "p95_ms"],
        var_name="percentile",
        value_name="ms",
    )
    fig = px.bar(
        melted,
        x="operation",
        y="ms",
        color="percentile",
        barmode="group",
        log_y=True,
        hover_data=["calls"],
        color_discrete_sequence=["#1565c0", "#c62828"],
    )
    fig.update_layout(margin=PLOT_MARGIN, height=320, xaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption("The logarithmic scale shows the median and 95th percentile of recorded latency.")


def _drift_area(drift: dict) -> None:
    st.subheader("Classifier output over time")
    if not drift["points"]:
        st.info("No classification events in this window.")
        return
    df = pd.DataFrame(drift["points"])
    fig = px.area(
        df,
        x="day",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        markers=True,
    )
    fig.update_layout(margin=PLOT_MARGIN, height=320, xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Grouped by classification time. The mix can change with incoming complaints "
        "even if model quality stays the same."
    )


def _violation_log(*, refresh: bool) -> None:
    st.subheader("Guardrail violation log")
    layer = st.selectbox("Layer", GUARDRAIL_LAYERS)
    selected = None if layer == "all" else layer
    if refresh:
        api_client.llmops_guardrails.clear(layer=selected)
    data = api_client.llmops_guardrails(layer=selected)
    if not data["items"]:
        st.info(
            "No recorded violations match this filter. Some checks may have been skipped or unavailable."
        )
        return
    df = pd.DataFrame(data["items"])[
        ["created_at", "layer", "code", "message", "version", "guardrail_status", "complaint_id"]
    ]
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "created_at": st.column_config.DatetimeColumn("When", format="YYYY-MM-DD HH:mm"),
            "layer": "Layer",
            "code": "Rule",
            "message": st.column_config.TextColumn("Detail", width="large"),
            "version": st.column_config.NumberColumn("Draft v", format="%d"),
            "guardrail_status": "Run status",
            "complaint_id": "Complaint",
        },
    )
    st.caption(f"{data['total_violations']:,} violation(s) match this filter.")


st.title("🔬 LLMOps Observatory")
tour.render("llmops")
refresh = refresh_control(
    "Refresh metrics",
    "Model call summaries and recorded violations",
    api_client.CACHE_TTL_MONITORING_S,
)
if refresh:
    for summary in (
        api_client.llmops_costs,
        api_client.llmops_routing,
        api_client.llmops_latency,
        api_client.llmops_drift,
    ):
        summary.clear(days=WINDOW_DAYS)

try:
    costs = api_client.llmops_costs(days=WINDOW_DAYS)
    routing = api_client.llmops_routing(days=WINDOW_DAYS)
    latency = api_client.llmops_latency(days=WINDOW_DAYS)

    _summary_cards(costs, routing)
    st.divider()
    _cost_chart(costs)

    left, right = st.columns(2)
    with left:
        _routing_pie(routing)
    with right:
        _latency_bars(latency)

    _drift_area(api_client.llmops_drift(days=WINDOW_DAYS))
    st.divider()
    _violation_log(refresh=refresh)
except ApiError as exc:
    if exc.status_code == 401:
        st.warning("Session expired — please sign in again.")
        st.rerun()
    st.error(f"Could not load LLMOps data: {exc.detail}")
