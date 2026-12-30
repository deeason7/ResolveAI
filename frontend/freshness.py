"""Let a reader reload the visible results without clearing unrelated caches."""

import streamlit as st

import api_client


def refresh_control(label: str, subject: str, ttl: int = api_client.CACHE_TTL_REFERENCE_S) -> bool:
    info, button = st.columns([4, 1], vertical_alignment="center")
    info.caption(f"{subject} may be cached for up to {ttl // 60} minutes.")
    return button.button(label, width="stretch")


def refresh_charts(company_limit: int) -> None:
    if refresh_control("Refresh charts", "Chart data and company counts"):
        api_client.sentiment_trends.clear(days=365)
        api_client.products_breakdown.clear()
        api_client.companies_risk.clear(limit=company_limit)
