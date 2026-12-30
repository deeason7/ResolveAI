"""Trends, product volume, urgency and descriptive company totals."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import api_client
import tour
from api_client import ApiError
from freshness import refresh_charts
from theme import PLOT_MARGIN, SENTIMENT_COLORS

SCORECARD_COMPANIES = 15


def _weekly_trend() -> None:
    st.subheader("Sentiment trend (weekly)")
    trends = api_client.sentiment_trends(days=365)
    df = pd.DataFrame(trends["points"], columns=["day", "sentiment", "count"])
    if df.empty:
        st.info("No complaints in the last year.")
        return
    df["day"] = pd.to_datetime(df["day"])
    # The API stays day-granular on purpose; the weekly roll-up is one line here.
    weekly = df.groupby([pd.Grouper(key="day", freq="W"), "sentiment"])["count"].sum().reset_index()
    fig = px.line(
        weekly,
        x="day",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        markers=True,
    )
    fig.update_layout(margin=PLOT_MARGIN, height=340, xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")


def _product_treemap(items: list[dict]) -> None:
    st.subheader("Product breakdown")
    df = pd.DataFrame(
        [
            {
                "product": row["product"],
                "total": row["total"],
                "urgent": row["urgency_counts"].get("4", 0) + row["urgency_counts"].get("5", 0),
            }
            for row in items
            if row["total"] > 0
        ]
    )
    if df.empty:
        st.info("No complaints yet.")
        return
    fig = px.treemap(
        df,
        path=["product"],
        values="total",
        color="urgent",
        color_continuous_scale="Reds",
        hover_data=["urgent"],
    )
    fig.update_layout(margin=PLOT_MARGIN, height=380)
    st.plotly_chart(fig, width="stretch")
    st.caption("Sized by complaint volume, colored by classified urgent (U4+U5) count.")


def _urgency_histogram(items: list[dict]) -> None:
    st.subheader("Urgency distribution")
    counts = {f"U{u}": 0 for u in range(1, 6)}
    unclassified = 0
    for row in items:
        unclassified += row["unclassified"]
        for u in range(1, 6):
            counts[f"U{u}"] += row["urgency_counts"].get(str(u), 0)
    df = pd.DataFrame(
        {"urgency": [*counts.keys(), "n/a"], "count": [*counts.values(), unclassified]}
    )
    fig = px.bar(
        df,
        x="urgency",
        y="count",
        color="urgency",
        color_discrete_sequence=px.colors.sequential.Reds + ["#9e9e9e"],
    )
    fig.update_layout(
        margin=PLOT_MARGIN, height=380, showlegend=False, xaxis_title=None, yaxis_title=None
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("The n/a bar counts records without a classification.")


def _company_summary() -> None:
    st.subheader("Company complaints and urgency")
    rows = api_client.companies_risk(limit=SCORECARD_COMPANIES)["items"]
    if not rows:
        st.info("No complaints yet.")
        return

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "company": "Company",
            "total_complaints": st.column_config.NumberColumn("Complaints", format="%d"),
            "avg_urgency": st.column_config.NumberColumn("Avg urgency", format="%.2f"),
            "urgent_count": st.column_config.NumberColumn("Urgent (U4+)", format="%d"),
            "extreme_negative_count": st.column_config.NumberColumn("Extreme neg.", format="%d"),
        },
    )
    st.caption(
        "PostgreSQL counts complaints and recorded severity labels. "
        "Volume alone cannot establish wrongdoing or a consumer outcome."
    )


st.title("📈 Analytics")
tour.render("analytics")
refresh_charts(SCORECARD_COMPANIES)

try:
    _weekly_trend()
    st.divider()
    breakdown = api_client.products_breakdown()["items"]
    left, right = st.columns(2)
    with left:
        _product_treemap(breakdown)
    with right:
        _urgency_histogram(breakdown)
    st.divider()
    _company_summary()
except ApiError as exc:
    if exc.status_code == 401:
        st.warning("Session expired — please sign in again.")
        st.rerun()
    st.error(f"Could not load analytics: {exc.detail}")
