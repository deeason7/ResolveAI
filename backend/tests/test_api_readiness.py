import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from asyncpg import InvalidPasswordError
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.routes import readiness
from app.middleware.rate_limit import limiter

_READY = "/api/v1/ready"
_TOKEN = "synthetic-readiness-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}
_REVISION = "81" * 20


@pytest_asyncio.fixture()
async def readiness_database(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    monkeypatch.setattr(readiness, "engine", engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture()
def configured_readiness(monkeypatch, tmp_path, fake_redis):
    revision_file = tmp_path / "BUILD_REVISION"
    monkeypatch.setattr(readiness, "_REVISION_FILE", revision_file)
    monkeypatch.setattr(readiness, "get_default_redis", lambda: fake_redis)
    monkeypatch.setenv("READINESS_TOKEN", _TOKEN)
    monkeypatch.setenv("BUILD_REVISION", "24" * 20)
    revision_file.write_text(f"{_REVISION}\n", encoding="ascii")
    return revision_file


async def _stamp(engine, revisions):
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32))"))
        await connection.execute(
            text("INSERT INTO alembic_version VALUES (:revision)"),
            [{"revision": revision} for revision in revisions],
        )


async def test_readiness_requires_dedicated_token_before_any_probe(client, monkeypatch):
    database_checks = AsyncMock()
    redis_check = AsyncMock()
    monkeypatch.setattr(readiness, "_database_checks", database_checks)
    monkeypatch.setattr(readiness, "_redis_check", redis_check)
    monkeypatch.delenv("READINESS_TOKEN", raising=False)
    assert (await client.get(_READY, headers=_HEADERS)).status_code == 404

    monkeypatch.setenv("READINESS_TOKEN", _TOKEN)
    assert (await client.get(_READY)).status_code == 401
    assert (
        await client.get(_READY, headers={"Authorization": "Bearer invalid-token"})
    ).status_code == 401
    database_checks.assert_not_called()
    redis_check.assert_not_called()


async def test_readiness_checks_packaged_head_and_uses_baked_revision(
    client, readiness_database, configured_readiness
):
    await _stamp(readiness_database, readiness._expected_heads())
    response = await client.get(_READY, headers=_HEADERS)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json() == {
        "status": "ready",
        "revision": _REVISION,
        "checks": {"database": "ok", "schema": "ok", "redis": "ok"},
    }


@pytest.mark.parametrize("stamp", [None, "stale"])
async def test_uninitialized_and_stale_schema_fail_without_changing_database(
    client, readiness_database, configured_readiness, stamp
):
    if stamp is not None:
        await _stamp(readiness_database, [stamp])
    response = await client.get(_READY, headers=_HEADERS)
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "revision": _REVISION,
        "checks": {"database": "ok", "schema": "mismatch", "redis": "ok"},
    }
    async with readiness_database.connect() as connection:
        if stamp is None:
            assert not await connection.run_sync(
                lambda conn: inspect(conn).has_table("alembic_version")
            )
        else:
            assert await connection.scalar(text("SELECT version_num FROM alembic_version")) == stamp


async def test_invalid_baked_revision_cannot_be_overridden_by_environment(
    client, readiness_database, configured_readiness
):
    configured_readiness.write_text("invalid-build-revision", encoding="ascii")
    await _stamp(readiness_database, readiness._expected_heads())
    response = await client.get(_READY, headers=_HEADERS)
    assert response.status_code == 503
    assert response.json()["revision"] is None
    assert response.json()["checks"] == {"database": "ok", "schema": "ok", "redis": "ok"}


async def test_redis_outage_is_reported_without_breaking_liveness(
    client, readiness_database, configured_readiness, fake_redis, monkeypatch
):
    await _stamp(readiness_database, readiness._expected_heads())
    error = RedisConnectionError("internal Redis details")
    monkeypatch.setattr(fake_redis, "ping", AsyncMock(side_effect=error))

    def storage_unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr(limiter, "_check_request_limit", storage_unavailable)
    health = await client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert health.headers["Cache-Control"] == "no-store"
    process_id = health.headers["X-ResolveAI-Process"]
    assert len(process_id) == 32
    second_health = await client.get("/api/v1/health")
    assert second_health.headers["X-ResolveAI-Process"] == process_id
    response = await client.get(_READY, headers=_HEADERS)
    assert response.status_code == 503
    assert response.json()["checks"] == {"database": "ok", "schema": "ok", "redis": "unavailable"}
    assert "internal Redis details" not in response.text


async def test_unavailable_database_still_reports_redis(client, configured_readiness, monkeypatch):
    def connection_unavailable():
        raise InvalidPasswordError("internal PostgreSQL details")

    monkeypatch.setattr(readiness, "engine", SimpleNamespace(connect=connection_unavailable))
    response = await client.get(_READY, headers=_HEADERS)
    assert response.status_code == 503
    assert response.json()["checks"] == {
        "database": "unavailable",
        "schema": "not_checked",
        "redis": "ok",
    }
    assert "internal PostgreSQL details" not in response.text


async def test_slow_redis_check_finishes_within_deadline(
    client, configured_readiness, fake_redis, monkeypatch
):
    monkeypatch.setattr(readiness, "_database_checks", AsyncMock(return_value=("ok", "ok")))
    monkeypatch.setattr(readiness, "_TIMEOUT_SECONDS", 0.01)

    async def stalled_ping():
        await asyncio.Event().wait()

    monkeypatch.setattr(fake_redis, "ping", stalled_ping)
    response = await asyncio.wait_for(client.get(_READY, headers=_HEADERS), timeout=1)
    assert response.status_code == 503
    assert response.json()["checks"] == {"database": "ok", "schema": "ok", "redis": "unavailable"}
