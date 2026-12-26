"""Exercise the readiness script used by the Space image job without Docker."""

import asyncio
import runpy
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_space_readiness.py"
wait_for_state = runpy.run_path(str(SCRIPT))["wait_for_state"]


def client_for(respond):
    return httpx.AsyncClient(
        base_url="http://fixture/api/v1", transport=httpx.MockTransport(respond)
    )


@pytest.mark.parametrize(
    "health,ready", [(502, 502), (503, 503), (504, 504), (200, 502), (200, 504)]
)
async def test_gateway_failures_cannot_skip_the_deadline(health, ready):
    def respond(request):
        return httpx.Response(health if request.url.path == "/api/v1/health" else ready)

    async with client_for(respond) as client:
        # A zero budget cancels at the first suspension, without a wall-clock wait.
        with pytest.raises(TimeoutError):
            await wait_for_state(client, "source", "none", timeout=0)


async def test_deadline_includes_blocked_requests():
    async def blocked(request):
        await asyncio.Future()

    async with client_for(blocked) as client:
        with pytest.raises(TimeoutError):
            await wait_for_state(client, "source", "none", timeout=0)


@pytest.mark.parametrize("bad_body", [b"<html>Starting</html>", b"null", b"[]", b"{}"])
async def test_gateway_body_cannot_confirm_an_expected_outage(bad_body):
    def respond(request):
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(503, content=bad_body)

    async with client_for(respond) as client:
        with pytest.raises(TimeoutError):
            await wait_for_state(client, "source", "redis", timeout=0)


async def test_transient_gateway_response_recovers_within_the_same_deadline():
    attempts = 0

    def respond(request):
        nonlocal attempts
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        attempts += 1
        if attempts == 1:
            return httpx.Response(502)
        return httpx.Response(
            200,
            json={
                "status": "ready",
                "revision": "source",
                "checks": {"database": "ok", "schema": "ok", "redis": "ok"},
            },
        )

    async with client_for(respond) as client:
        await wait_for_state(client, "source", "none", timeout=5)
    assert attempts == 2


@pytest.mark.parametrize(
    ("outage", "database", "schema", "redis"),
    [
        ("none", "ok", "ok", "ok"),
        ("database", "unavailable", "not_checked", "ok"),
        ("redis", "ok", "ok", "unavailable"),
    ],
)
async def test_expected_dependency_outage_is_distinct_from_gateway_failure(
    outage, database, schema, redis
):
    def respond(request):
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.path == "/api/v1/ready"
        assert request.headers["Authorization"] == "Bearer fixture-check"
        return httpx.Response(
            200 if outage == "none" else 503,
            json={
                "status": "ready" if outage == "none" else "not_ready",
                "revision": "source",
                "checks": {"database": database, "schema": schema, "redis": redis},
            },
        )

    async with client_for(respond) as client:
        with pytest.raises(TimeoutError):
            await wait_for_state(client, "stale-source", outage, timeout=0)
        await wait_for_state(client, "source", outage, timeout=1)
