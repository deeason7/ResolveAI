"""Submit a synthetic complaint and open the saved case."""

from __future__ import annotations

import streamlit as st

import api_client
from api_client import ApiError
from intake import OPTIONAL_FIELDS, can_submit_complaint, complaint_payload

SAVED_CASE_KEY = "intake_saved_case_id"

st.title("Complaint Intake")

user = api_client.current_user() or {}
if not can_submit_complaint(user.get("role"), demo=api_client.is_demo()):
    st.info("Complaint intake is available to staff reviewers.")
    st.stop()

saved_id = st.session_state.get(SAVED_CASE_KEY)
if saved_id:
    st.success("Complaint saved. Open the case to begin review.")
    st.caption(f"Complaint ID {saved_id}")
    open_case, start_another = st.columns(2)
    if open_case.button("Open complaint", type="primary"):
        st.session_state["detail_complaint_id"] = saved_id
        st.switch_page("pages/complaint_detail.py")
    if start_another.button("Start another complaint"):
        st.session_state.pop(SAVED_CASE_KEY, None)
        st.rerun()
    st.stop()

st.caption("Use synthetic details for this demonstration. Leave out real personal information.")
with st.form("complaint_intake"):
    narrative = st.text_area("Complaint narrative", height=180, max_chars=20_000)
    st.caption("Case details are optional.")
    details = {}
    columns = st.columns(3)
    for index, (field, label) in enumerate(OPTIONAL_FIELDS):
        details[field] = columns[index % len(columns)].text_input(
            label, max_chars=2 if field == "state" else 255
        )
    submitted = st.form_submit_button("Submit complaint", type="primary")

if submitted:
    try:
        payload = complaint_payload(narrative, details)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    try:
        with st.spinner("Saving complaint…"):
            complaint = api_client.submit_complaint(payload)
    except ApiError as exc:
        if exc.status_code == 401 and not api_client.is_authenticated():
            st.rerun()
        st.error(exc.detail)
        if exc.status_code == 0 or exc.status_code >= 500:
            st.info("Retry with the same details to reuse this submission.")
    else:
        st.session_state[SAVED_CASE_KEY] = complaint["id"]
        st.rerun()
