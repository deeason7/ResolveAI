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
  -e HF_HUB_OFFLINE=1 -e PUBLIC_REGISTRATION_ENABLED=false
  -e DEMO_EMAIL=viewer@example.com -e DEMO_PASSWORD=disposable-viewer-only
  -e JOB_LEASE_SECONDS=8 -e JOB_HEARTBEAT_SECONDS=2 -e JOB_MAX_ATTEMPTS=2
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

# Provision the two synthetic users without opening public registration.
provision() {
  docker exec -i -e FIXTURE_PASSWORD="$3" "$app" python - \
    --database-url-env DATABASE_URL create --email "$1" --full-name "Synthetic $2" \
    --role "$2" --password-env FIXTURE_PASSWORD --apply < "$repo/scripts/manage_users.py"
}
provision viewer@example.com viewer disposable-viewer-only
provision analyst@example.com analyst disposable-analyst-only

check() {
  docker exec -i "$app" python - "$revision" "$1" < "$repo/scripts/check_space_readiness.py"
}

# Exercise the incumbent dashboard against the new API, then read the
# candidate client directly from the image that survived both outages.
git -C "$repo" show "$incumbent:frontend/api_client.py" | docker exec -i "$app" \
  python -c 'import sys; open("/tmp/incumbent_client.py","wb").write(sys.stdin.buffer.read())'

client_check() {
  docker exec -i -e API_URL=http://127.0.0.1:7860 "$app" /opt/dashboard/bin/python - "$1" <<'PY'
import sys
from types import SimpleNamespace
state = {}
sys.modules["streamlit"] = SimpleNamespace(session_state=state, cache_data=lambda **kw: lambda f:f)
if sys.argv[1] == "before":
    sys.path.insert(0, "/tmp")
    import incumbent_client as client
else:
    sys.path.insert(0, "/dashboard")
    import api_client as client
assert client.auth_capabilities()["public_registration_enabled"] is False
try:
    client.register("new@example.com", "Synthetic Viewer", "disposable-viewer-only")
except client.ApiError as exc:
    assert exc.status_code == 403
else:
    raise AssertionError("The demo accepted public registration")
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
assert client.me()["email"] == client.DEMO_EMAIL
state["detail_id_input"] = "synthetic-case"
client.logout()
assert not client.is_authenticated()
if sys.argv[1] == "after":
    assert "detail_id_input" not in state
print("Viewer login, refresh and local logout passed", sys.argv[1])
PY
}
check none
# A green API alone cannot establish that the dashboard can start a session.
docker exec -i "$app" /opt/dashboard/bin/python - <<'PY'
import asyncio
import httpx
from websockets.asyncio.client import connect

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
    async with connect(
        "ws://127.0.0.1:7860/_stcore/stream",
        subprotocols=["streamlit"], open_timeout=5, proxy=None,
    ) as ws:
        assert ws.subprotocol == "streamlit"
    print("Dashboard HTML, WebSocket and API routing passed")

asyncio.run(check_dashboard())
PY
client_check before
docker exec -i "$app" python - exercise < "$repo/scripts/check_space_workflow.py"
for dependency in redis database; do
  container="$redis"
  if [[ $dependency = database ]]; then container="$pg"; fi
  docker stop "$container" >/dev/null
  check "$dependency"
  docker start "$container" >/dev/null
  check none
done
client_check after
docker exec -i "$app" python - verify < "$repo/scripts/check_space_workflow.py"
check none
