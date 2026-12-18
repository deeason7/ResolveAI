#!/usr/bin/env bash
# Exercise a locally built Space image with disposable stores and no host ports.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
image=${1:?specify the built image}
revision=$(git -C "$repo" rev-parse --verify HEAD)
incumbent=$(git -C "$repo" rev-parse --verify "${2:-origin/main}^{commit}")
prefix="resolveai-check-$$-$RANDOM"
pg="$prefix-pg"
redis="$prefix-redis"
app="$prefix-app"
cleanup() {
  docker rm -fv "$app" "$redis" "$pg" >/dev/null 2>&1 || true
  docker network rm "$prefix" >/dev/null 2>&1 || true
}
docker network create --internal "$prefix" >/dev/null
trap cleanup EXIT
docker run -d --name "$pg" --network "$prefix" -e POSTGRES_USER=fixture \
  -e POSTGRES_PASSWORD=fixture -e POSTGRES_DB=fixture postgres:16.3-alpine >/dev/null
docker run -d --name "$redis" --network "$prefix" redis:7.2-alpine >/dev/null
config=(--network "$prefix" -e ENVIRONMENT=development -e LLM_SKIP_LOCAL=true
  -e "DATABASE_URL=postgresql+asyncpg://fixture:fixture@$pg:5432/fixture"
  -e "REDIS_URL=redis://$redis:6379/0"
  -e NEO4J_URI=bolt://127.0.0.1:1 -e NEO4J_PASSWORD=fixture
  -e JWT_SECRET_KEY=isolated-integration-test-only-secret-1
  -e JWT_REFRESH_SECRET_KEY=isolated-integration-test-only-secret-2
  -e READINESS_TOKEN=fixture-check)
for attempt in {1..30}; do
  if docker exec "$pg" pg_isready -h 127.0.0.1 -U fixture >/dev/null; then break; fi
  sleep 1
done
docker run --rm "${config[@]}" --entrypoint alembic "$image" upgrade head
docker run -d --name "$app" "${config[@]}" "$image" >/dev/null

check() {
  docker exec -i "$app" python - "$revision" "$1" <<'PY'
import sys, time, httpx
revision, outage = sys.argv[1:]
expected = dict(database="ok", schema="ok", redis="ok")
if outage != "none":
    expected[outage] = "unavailable"
if outage == "database":
    expected["schema"] = "not_checked"
deadline = time.monotonic() + 45
with httpx.Client(base_url="http://127.0.0.1:7860/api/v1", timeout=8) as client:
    while True:
        try:
            live = client.get("/health")
            response = client.get("/ready", headers={"Authorization":"Bearer fixture-check"})
            if live.status_code in (502, 503, 504) or response.status_code in (502, 504):
                time.sleep(1)
                continue
            body = response.json()
            if (live.status_code == 200 and live.json()["status"] == "ok"
                and response.status_code == (200 if outage == "none" else 503)
                and body["revision"] == revision and body["checks"] == expected
                and body["status"] == ("ready" if outage == "none" else "not_ready")):
                print(revision, body["checks"], flush=True)
                break
        except httpx.TransportError:
            pass
        if time.monotonic() >= deadline:
            raise SystemExit(f"Readiness did not converge for outage={outage}")
        time.sleep(1)
PY
}

client_check() {
  git -C "$repo" show "$1:frontend/api_client.py" | docker exec -i "$app" \
    python -c 'import sys; open("/tmp/checked_client.py","wb").write(sys.stdin.buffer.read())'
  docker exec -i -e API_URL=http://127.0.0.1:7860 "$app" python - "$2" <<'PY'
import sys
from types import SimpleNamespace
sys.path.insert(0, "/tmp")
sys.modules["streamlit"] = SimpleNamespace(session_state={}, cache_data=lambda **kw: lambda f:f)
import checked_client as client
email = "before@example.com"
password = "disposable-viewer-only"
assert client.auth_capabilities()["public_registration_enabled"] is True
if sys.argv[1] == "before":
    client.register(email, "Synthetic Viewer", password)
client.DEMO_EMAIL, client.DEMO_PASSWORD = email, password
client.start_demo()
assert client.is_demo()
try:
    client._request("POST", "/complaints/", json={"narrative": "Synthetic viewer write test"})
except client.ApiError as exc:
    assert exc.status_code == 403
else:
    raise AssertionError("Viewer write was allowed")
assert client.me()["role"] == "viewer"
assert client._try_refresh()
assert client.me()["email"] == email
client.logout()
assert not client.is_authenticated()
print("Viewer login, refresh and local logout passed", sys.argv[1])
PY
}
check none
# A green API alone cannot establish that the dashboard can start a session.
docker exec -i "$app" /opt/dashboard/bin/python - <<'PY'
import asyncio
import httpx
from tornado.websocket import websocket_connect

async def check_dashboard():
    origin = "http://127.0.0.1:7860"
    async with httpx.AsyncClient(base_url=origin) as client:
        for _ in range(30):
            page = await client.get("/")
            if page.status_code == 200 and "Streamlit" in page.text:
                break
            await asyncio.sleep(1)
        else:
            raise SystemExit("Dashboard did not start")
        assert (await client.get("/_stcore/health")).text == "ok"
        assert (await client.get("/api/v1/unknown")).status_code == 404
        assert (await client.post("/")).status_code == 403
    ws = await websocket_connect("ws://127.0.0.1:7860/_stcore/stream",
                                 subprotocols=["streamlit"], connect_timeout=5)
    assert ws.selected_subprotocol == "streamlit"
    ws.close()
    print("Dashboard HTML, WebSocket and API routing passed")

asyncio.run(check_dashboard())
PY
client_check "$incumbent" before
for dependency in redis database; do
  container="$redis"
  if [[ $dependency = database ]]; then container="$pg"; fi
  docker stop "$container" >/dev/null
  check "$dependency"
  docker start "$container" >/dev/null
  check none
done
client_check "$revision" after
# Exercise supervisor recovery without signalling any host process.
docker exec -i "$app" python - <<'PY'
import os, signal, time
from pathlib import Path

def workers():
    found = set()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"app.workers.hosted" in path.read_bytes().split(b"\x00"):
                found.add(int(path.parent.name))
        except FileNotFoundError:
            continue
    return found

original = workers()
assert len(original) == 1, original
os.kill(next(iter(original)), signal.SIGTERM)
for _ in range(60):
    current = workers()
    if len(current) == 1 and current.isdisjoint(original):
        time.sleep(2)
        if workers() == current:
            print("Supervisor replaced the hosted worker")
            break
    time.sleep(0.5)
else:
    raise SystemExit("Worker failed to restart")
PY
check none
