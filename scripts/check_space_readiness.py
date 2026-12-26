"""Check the local Space image during startup, a dependency outage or recovery."""

import asyncio
import sys

import httpx


def response_body(response: httpx.Response) -> dict:
    # During startup the gateway can return HTML with the same 503 status
    # as a correctly diagnosed dependency outage.
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


async def wait_for_state(
    client: httpx.AsyncClient, revision: str, outage: str, *, timeout: float = 45
) -> None:
    checks = {"database": "ok", "schema": "ok", "redis": "ok"}
    if outage != "none":
        checks[outage] = "unavailable"
    if outage == "database":
        checks["schema"] = "not_checked"
    status = "ready" if outage == "none" else "not_ready"
    code = 200 if outage == "none" else 503

    # Include in-flight requests and backoff in the same deadline.
    async with asyncio.timeout(timeout):
        while True:
            try:
                live = await client.get("/health")
                ready = await client.get(
                    "/ready", headers={"Authorization": "Bearer fixture-check"}
                )
                if (
                    live.status_code == 200
                    and ready.status_code == code
                    and response_body(live).get("status") == "ok"
                ):
                    body = response_body(ready)
                    if (
                        body.get("revision") == revision
                        and body.get("checks") == checks
                        and body.get("status") == status
                    ):
                        print(revision, checks, flush=True)
                        return
            except httpx.TransportError:
                pass
            await asyncio.sleep(1)


async def main(revision: str, outage: str) -> None:
    async with httpx.AsyncClient(base_url="http://127.0.0.1:7860/api/v1", timeout=8) as client:
        try:
            await wait_for_state(client, revision, outage)
        except TimeoutError:
            raise SystemExit(f"Readiness did not converge for outage={outage}") from None


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
