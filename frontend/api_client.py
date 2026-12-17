"""
Backend API wrapper for the dashboard.

Every page talks to the backend through this module, never through raw
httpx — one place owns the base URL, bearer-token injection, the silent
refresh-and-retry on 401, and error translation into ApiError.

Token model mirrors the backend's auth design: the short-lived access
token lives in st.session_state and goes out as a Bearer header; the
refresh token is an httpOnly cookie we never see, carried by a per-session
httpx.Client whose cookie jar survives Streamlit reruns.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from time import monotonic, sleep
from typing import Any
from urllib.parse import quote

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://api:8000").rstrip("/")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "development")
API_PREFIX = "/api/v1"
TIMEOUT_S = httpx.Timeout(30.0, connect=5.0)
AUTH_TIMEOUT_S = httpx.Timeout(10.0, connect=5.0)
_GATEWAY_UNAVAILABLE = {502, 503, 504}

_CLIENT_KEY = "_http_client"
_TOKEN_KEY = "access_token"
_USER_KEY = "user"
_DEMO_KEY = "demo_mode"

# Public walk-up credentials require an administrator-provisioned viewer.
# Both the backend and this client refuse an elevated demo identity.
DEMO_EMAIL = os.environ.get("DEMO_EMAIL", "demo@resolveai-demo.com")
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-resolveai-2026")

# Read-through caching for global, read-only aggregates. These endpoints return
# the same payload for every authenticated user — cost/latency/routing rollups,
# graph neighborhoods, sentiment/product/company aggregates over a fixed corpus,
# nearest-neighbour search in a static index. Because the answer doesn't depend
# on *who* asks, one short-lived cache is shared safely across reruns, pages, and
# even users on the same server. Live, per-pipeline reads (board, triage, a single
# complaint/resolution) are deliberately left uncached below — they must reflect
# the most recent write, and caching keyed on the request args (which is all
# st.cache_data sees) can't observe a status flip the worker just made.
#
# Two tiers, by how fast the underlying data actually moves:
CACHE_TTL_MONITORING_S = 300  # 5 min — LLMOps; llm_logs grows on every model call
CACHE_TTL_REFERENCE_S = 900  # 15 min — corpus/graph aggregates, static between reseeds


class ApiError(Exception):
    """Backend call failed. status_code 0 means the API was unreachable."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"[{status_code}] {detail}")


def _http() -> httpx.Client:
    """The session's HTTP client. Streamlit reruns the script top-to-bottom on
    every interaction, so anything that must outlive a rerun — here, the
    refresh-cookie jar — has to live in session_state, not module globals."""
    if _CLIENT_KEY not in st.session_state:
        if ENVIRONMENT != "development" and httpx.URL(API_URL).scheme != "https":
            raise ApiError(0, "Server configuration requires an HTTPS API_URL outside development.")
        st.session_state[_CLIENT_KEY] = httpx.Client(
            base_url=API_URL + API_PREFIX, timeout=TIMEOUT_S
        )
    return st.session_state[_CLIENT_KEY]


def _humanize_validation(errors: list[Any]) -> str:
    """Translate FastAPI's 422 validation list into plain language.

    The raw payload — e.g. ``[{'type': 'value_error', 'loc': ['body', 'email'],
    'msg': 'value is not a valid email address: ...'}]`` — is for developers;
    users get one readable sentence per offending field instead of dict syntax.
    """
    parts: list[str] = []
    for err in errors:
        if not isinstance(err, dict):
            parts.append(str(err))
            continue
        loc = err.get("loc") or []
        # loc is like ["body", "email"]; the last hop is the field name.
        field = str(loc[-1]) if loc else ""
        if field == "email":
            parts.append("Please enter a valid email address.")
            continue
        label = field.replace("_", " ").capitalize() if field else "Input"
        # Pydantic v2 prefixes custom-validator messages with "Value error, ".
        msg = str(err.get("msg", "is invalid"))
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        parts.append(f"{label}: {msg}")
    return " ".join(parts) if parts else "Please check your input and try again."


def _detail(resp: httpx.Response) -> str:
    """Best human-readable explanation for a failed response.

    FastAPI returns a plain-string ``detail`` for HTTPExceptions (already
    user-facing) but a structured *list* for 422 validation errors — the latter
    is run through ``_humanize_validation`` instead of being str()'d into a wall
    of dict syntax.
    """
    try:
        payload = resp.json()
    except ValueError:
        if resp.status_code in _GATEWAY_UNAVAILABLE:
            return "API temporarily unavailable. Please try again."
        return resp.text or f"HTTP {resp.status_code}"
    detail = payload.get("detail", resp.text) if isinstance(payload, dict) else resp.text
    if isinstance(detail, list):
        return _humanize_validation(detail)
    return str(detail)


def _send_read(client: httpx.Client, path: str, **kwargs: Any) -> httpx.Response:
    """Give only the signed-out startup check a longer gateway retry sequence."""
    timeout = httpx.Timeout(kwargs.get("timeout", TIMEOUT_S))
    deadline = monotonic() + (timeout.read or 0)
    delays = iter((1, 2, 4, 8, 8) if path == "/auth/capabilities" else (1,))
    while True:
        error = None
        try:
            response = client.request("GET", path, **kwargs)
        except (httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            error = exc
            response = None
        if response is not None and response.status_code not in _GATEWAY_UNAVAILABLE:
            return response

        delay = next(delays, None)
        hint = response.headers.get("Retry-After") if response is not None else None
        if delay is not None and hint is not None:
            hint = hint.strip()
            # Unsupported dates or delays outside this window require a later action.
            delay = max(delay, float(hint)) if hint.isascii() and hint.isdecimal() else None
        if delay is not None and deadline - monotonic() > delay + 1:
            sleep(delay)
            remaining = deadline - monotonic()
            if remaining > 1:
                connect = min(remaining, timeout.connect or remaining)
                kwargs["timeout"] = httpx.Timeout(remaining, connect=connect)
                continue

        if error is not None:
            raise error
        assert response is not None
        return response


def _send(method: str, path: str, **kwargs: Any) -> httpx.Response:
    """Translate transport failures without echoing URLs or credentials into the UI."""
    try:
        client = _http()
        if method == "GET":
            return _send_read(client, path, **kwargs)
        return client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(0, "API unavailable or timed out. Please try again.") from exc


def _access_token(resp: httpx.Response) -> str:
    try:
        token = resp.json()["access_token"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ApiError(502, "Authentication returned an invalid response.") from exc
    if not isinstance(token, str) or not token:
        raise ApiError(502, "Authentication returned an invalid response.")
    return token


def _try_refresh() -> bool:
    """Trade the refresh cookie for a new access token. The jar sends the
    cookie and absorbs the rotated one automatically."""
    resp = _send("POST", "/auth/refresh", timeout=AUTH_TIMEOUT_S)
    if resp.status_code == 401:
        return False
    if resp.status_code != 200:
        raise ApiError(resp.status_code, _detail(resp))
    st.session_state[_TOKEN_KEY] = _access_token(resp)
    return True


def _request(method: str, path: str, *, _retried: bool = False, **kwargs: Any) -> httpx.Response:
    headers = dict(kwargs.pop("headers", {}))
    token = st.session_state.get(_TOKEN_KEY)
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resp = _send(method, path, headers=headers, **kwargs)

    if resp.status_code == 401 and token and not _retried:
        if _try_refresh():
            return _request(method, path, _retried=True, headers=headers, **kwargs)
        clear_session()  # refresh dead too — force a clean re-login

    if resp.status_code >= 400:
        raise ApiError(resp.status_code, _detail(resp))
    return resp


def _job_request(path: str, payload: dict | None = None) -> dict:
    """Retain a request key after an uncertain transport result, across reruns."""
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    pending = st.session_state.setdefault("pending_job_requests", {})
    identity = f"{path}:{digest}"
    if identity not in pending:
        if len(pending) >= 128:
            raise ApiError(
                0,
                "Too many uncertain requests; check prior submissions before signing out and trying again.",
            )
        pending[identity] = str(uuid.uuid4())
    try:
        result = _request(
            "POST",
            path,
            json=payload,
            headers={"Idempotency-Key": pending[identity]},
        ).json()
    except ApiError as exc:
        # A rejected request has no uncertain intent to retain. Network and
        # server errors can follow a commit, so their key survives a rerun.
        if 400 <= exc.status_code < 500:
            pending.pop(identity, None)
        raise
    pending.pop(identity, None)
    return result


# ── auth & session ────────────────────────────────────────────────────────────


def is_authenticated() -> bool:
    return _TOKEN_KEY in st.session_state


def current_user() -> dict | None:
    return st.session_state.get(_USER_KEY)


def clear_session() -> None:
    # "tour_step" belongs to tour.py — popped here so a demo logout fully
    # resets the guided tour (importing tour would be circular).
    for key in (
        _TOKEN_KEY,
        _USER_KEY,
        _DEMO_KEY,
        "tour_step",
        "review_draft_snapshot",
        "manual_response_editor",
        "prepared_response_export",
        "intake_saved_case_id",
        "manual_triage_snapshot",
        "pending_job_requests",
    ):
        st.session_state.pop(key, None)
    client = st.session_state.pop(_CLIENT_KEY, None)
    if client is not None:
        client.close()


def is_demo() -> bool:
    return bool(st.session_state.get(_DEMO_KEY))


def start_demo() -> None:
    """Use an existing viewer account; provisioning is an administrative task."""
    clear_session()
    try:
        login(DEMO_EMAIL, DEMO_PASSWORD)
        if (current_user() or {}).get("role") != "viewer":
            raise ApiError(403, "Demo account must have viewer access; contact an administrator")
    except ApiError:
        clear_session()
        raise
    st.session_state[_DEMO_KEY] = True


def auth_capabilities() -> dict:
    response = _request("GET", "/auth/capabilities")
    try:
        data = response.json()
    except ValueError:
        data = None
    if (
        response.status_code != 200
        or not isinstance(data, dict)
        or not isinstance(data.get("public_registration_enabled"), bool)
    ):
        raise ApiError(502, "The API returned invalid access settings.")
    return data


def login(email: str, password: str) -> None:
    clear_session()
    try:
        resp = _send(
            "POST",
            "/auth/login",
            json={"email": email, "password": password},
            timeout=AUTH_TIMEOUT_S,
        )
        if resp.status_code != 200:
            raise ApiError(resp.status_code, _detail(resp))
        token = _access_token(resp)
        profile = _send(
            "GET",
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
            timeout=AUTH_TIMEOUT_S,
        )
        if profile.status_code != 200:
            raise ApiError(profile.status_code, _detail(profile))
        try:
            user = profile.json()
        except ValueError as exc:
            raise ApiError(502, "Authentication returned an invalid profile.") from exc
        if not isinstance(user, dict):
            raise ApiError(502, "Authentication returned an invalid profile.")
    except ApiError:
        clear_session()
        raise
    # Publish authentication only once both token and profile were obtained.
    st.session_state[_TOKEN_KEY] = token
    st.session_state[_USER_KEY] = user


def register(email: str, full_name: str, password: str) -> None:
    """Create an account. Does NOT sign in — the user logs in explicitly afterward."""
    resp = _send(
        "POST",
        "/auth/register",
        json={"email": email, "full_name": full_name, "password": password},
        timeout=AUTH_TIMEOUT_S,
    )
    if resp.status_code != 201:
        raise ApiError(resp.status_code, _detail(resp))


def logout() -> None:
    try:
        _request("POST", "/auth/logout")
    except ApiError:
        pass  # revocation is best-effort; the local session dies regardless
    clear_session()


def me() -> dict:
    return _request("GET", "/auth/me").json()


# ── complaints ────────────────────────────────────────────────────────────────


def list_complaints(**filters: Any) -> dict:
    params = {k: v for k, v in filters.items() if v is not None}
    return _request("GET", "/complaints/", params=params).json()


def triage_queue(**filters: Any) -> dict:
    params = {k: v for k, v in filters.items() if v is not None}
    return _request("GET", "/complaints/queue", params=params).json()


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, show_spinner=False)
def facets() -> dict:
    """Distinct products + companies for the filter dropdowns — global and static
    between reseeds, so it's cached like the other reference aggregates."""
    return _request("GET", "/complaints/facets").json()


def get_complaint(complaint_id: str) -> dict:
    return _request("GET", f"/complaints/{complaint_id}").json()


def save_manual_classification(
    complaint_id: str,
    *,
    expected_case_version: int,
    sentiment: str,
    intent: str,
    urgency: int,
    reason: str,
) -> dict:
    return _request(
        "PATCH",
        f"/complaints/{complaint_id}/classification",
        json={
            "expected_case_version": expected_case_version,
            "sentiment": sentiment,
            "intent": intent,
            "urgency": urgency,
            "reason": reason,
        },
    ).json()


def submit_complaint(payload: dict) -> dict:
    return _job_request("/complaints/", payload)


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, max_entries=256, show_spinner=False)
def similar_complaints(complaint_id: str, limit: int = 5, product: str | None = None) -> dict:
    params: dict[str, Any] = {"limit": limit}
    if product:
        params["product"] = product
    return _request("GET", f"/complaints/{complaint_id}/similar", params=params).json()


# ── knowledge graph ───────────────────────────────────────────────────────────


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, max_entries=256, show_spinner=False)
def company_profile(name: str) -> dict:
    # quote(safe="") because company names contain commas, ampersands and the
    # odd slash — an unescaped "/" would split the path and 404.
    return _request("GET", f"/graph/company/{quote(name, safe='')}").json()


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, max_entries=256, show_spinner=False)
def graph_explore(node_id: str, depth: int = 2) -> dict:
    return _request("GET", "/graph/explore", params={"node_id": node_id, "depth": depth}).json()


# ── llmops ────────────────────────────────────────────────────────────────────


@st.cache_data(ttl=CACHE_TTL_MONITORING_S, show_spinner=False)
def llmops_costs(days: int = 90) -> dict:
    return _request("GET", "/llmops/costs", params={"days": days}).json()


@st.cache_data(ttl=CACHE_TTL_MONITORING_S, show_spinner=False)
def llmops_latency(days: int = 90) -> dict:
    return _request("GET", "/llmops/latency", params={"days": days}).json()


@st.cache_data(ttl=CACHE_TTL_MONITORING_S, show_spinner=False)
def llmops_routing(days: int = 90) -> dict:
    return _request("GET", "/llmops/routing", params={"days": days}).json()


@st.cache_data(ttl=CACHE_TTL_MONITORING_S, show_spinner=False)
def llmops_drift(days: int = 90) -> dict:
    return _request("GET", "/llmops/drift", params={"days": days}).json()


@st.cache_data(ttl=CACHE_TTL_MONITORING_S, show_spinner=False)
def llmops_guardrails(layer: str | None = None, limit: int = 100) -> dict:
    params: dict[str, Any] = {"limit": limit}
    if layer:
        params["layer"] = layer
    return _request("GET", "/llmops/guardrails", params=params).json()


# ── analytics ─────────────────────────────────────────────────────────────────


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, show_spinner=False)
def sentiment_trends(days: int = 30) -> dict:
    return _request("GET", "/analytics/sentiment/trends", params={"days": days}).json()


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, show_spinner=False)
def products_breakdown() -> dict:
    return _request("GET", "/analytics/products/breakdown").json()


@st.cache_data(ttl=CACHE_TTL_REFERENCE_S, show_spinner=False)
def companies_risk(limit: int = 10) -> dict:
    return _request("GET", "/analytics/companies/risk", params={"limit": limit}).json()


# ── resolutions ───────────────────────────────────────────────────────────────


def generate_resolution(complaint_id: str) -> dict:
    return _job_request(f"/resolutions/{complaint_id}/generate")


def get_resolution(complaint_id: str) -> dict:
    return _request("GET", f"/resolutions/{complaint_id}").json()


def list_revisions(complaint_id: str) -> list[dict]:
    return _request("GET", f"/resolutions/{complaint_id}/revisions").json()


def save_manual_resolution(
    complaint_id: str,
    *,
    expected_case_version: int,
    base_resolution_id: str | None,
    draft_text: str,
    reason: str,
) -> dict:
    return _request(
        "POST",
        f"/resolutions/{complaint_id}/manual",
        json={
            "expected_case_version": expected_case_version,
            "base_resolution_id": base_resolution_id,
            "draft_text": draft_text,
            "reason": reason,
        },
    ).json()


def approve_resolution(
    complaint_id: str,
    *,
    resolution_id: str,
    expected_case_version: int,
    confirm_manual_review: bool = False,
) -> dict:
    payload = {"resolution_id": resolution_id, "expected_case_version": expected_case_version}
    if confirm_manual_review:
        payload["confirm_manual_review"] = True
    return _request(
        "POST",
        f"/resolutions/{complaint_id}/approve",
        json=payload,
    ).json()


def export_resolution(
    complaint_id: str, *, resolution_id: str, expected_case_version: int
) -> bytes:
    response = _request(
        "POST",
        f"/resolutions/{complaint_id}/export",
        json={"resolution_id": resolution_id, "expected_case_version": expected_case_version},
    )
    if response.headers.get("content-type", "").split(";", 1)[0].lower() != "text/plain":
        raise ApiError(502, "The server returned an invalid response export.")
    return response.content


def simulate_delivery(
    complaint_id: str, *, resolution_id: str, expected_case_version: int, reason: str
) -> dict:
    return _request(
        "POST",
        f"/resolutions/{complaint_id}/simulate-delivery",
        json={
            "resolution_id": resolution_id,
            "expected_case_version": expected_case_version,
            "reason": reason,
        },
    ).json()


def close_case(
    complaint_id: str, *, resolution_id: str, expected_case_version: int, reason: str, outcome: str
) -> dict:
    return _request(
        "POST",
        f"/resolutions/{complaint_id}/close-case",
        json={
            "resolution_id": resolution_id,
            "expected_case_version": expected_case_version,
            "reason": reason,
            "outcome": outcome,
        },
    ).json()


def reject_resolution(
    complaint_id: str, feedback: str, *, resolution_id: str, expected_case_version: int
) -> dict:
    return _request(
        "POST",
        f"/resolutions/{complaint_id}/reject",
        json={
            "feedback": feedback,
            "resolution_id": resolution_id,
            "expected_case_version": expected_case_version,
        },
    ).json()


# ── workspace ─────────────────────────────────────────────────────────────────


def workspace_board() -> dict:
    return _request("GET", "/workspace/board").json()


def enqueue_classification(limit: int = 50) -> dict:
    return _request("POST", "/workspace/enqueue/classification", params={"limit": limit}).json()


def enqueue_resolution_batch(limit: int = 50) -> dict:
    return _request("POST", "/workspace/enqueue/resolution", params={"limit": limit}).json()


def failed_jobs(limit: int = 20) -> dict:
    return _request("GET", "/jobs/", params={"status": "failed", "limit": limit}).json()


def retry_job(job_id: str, *, expected_attempts: int, expected_retry_generation: int) -> dict:
    return _request(
        "POST",
        f"/jobs/{job_id}/retry",
        json={
            "expected_attempts": expected_attempts,
            "expected_retry_generation": expected_retry_generation,
        },
    ).json()
