"""Check the rebuilt API without following redirects or submitting credentials to login."""

import json
import os
import time
from http.client import HTTPException, HTTPSConnection

HOST = "deeason-resolveai.hf.space"


def read(path: str, token: str | None = None) -> dict:
    headers = {"Cache-Control": "no-cache"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    connection = HTTPSConnection(HOST, timeout=8)
    try:
        connection.request("GET", "/api/v1/" + path, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            return {}
        body = response.read(16385)
        if len(body) > 16384:
            return {}
        payload = json.loads(body)
        return payload if isinstance(payload, dict) else {}
    finally:
        connection.close()


def serving(source: str, token: str) -> bool:
    report = read("ready", token)
    return (
        report.get("revision") == source
        and report.get("status") == "ready"
        and report.get("checks") == {"database": "ok", "schema": "ok", "redis": "ok"}
        and read("auth/capabilities").get("public_registration_enabled") is False
    )


def main() -> None:
    source = os.environ["EXPECTED_SOURCE"]
    token = os.environ["READINESS_TOKEN"]
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if serving(source, token):
                print("Verified running API and disabled public registration", source)
                return
        except (HTTPException, OSError, ValueError):
            pass
        time.sleep(20)
    raise SystemExit(
        "Space did not confirm the expected ready API with public registration disabled. "
        "Inspect the build and access settings before retrying."
    )


if __name__ == "__main__":
    main()
