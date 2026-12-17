"""Token-gated release checks. The container liveness check is separate."""

import asyncio
import os
import re
from functools import cache
from hmac import compare_digest
from pathlib import Path
from typing import Literal

from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from asyncpg import InterfaceError, PostgresError
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.deps import bearer_scheme, get_default_redis
from app.database import engine
from app.middleware.rate_limit import limiter

router = APIRouter(tags=["infra"])
_BACKEND = Path(__file__).resolve().parents[3]
_REVISION_FILE = _BACKEND / "BUILD_REVISION"
_TIMEOUT_SECONDS = 4.0

DependencyStatus = Literal["ok", "unavailable"]
SchemaStatus = Literal["ok", "mismatch", "unavailable", "not_checked"]


class ReadinessChecks(BaseModel):
    database: DependencyStatus
    schema_status: SchemaStatus = Field(alias="schema")
    redis: DependencyStatus


class ReadinessReport(BaseModel):
    status: Literal["ready", "not_ready"]
    revision: str | None
    checks: ReadinessChecks


def _release_revision() -> str | None:
    try:
        revision = _REVISION_FILE.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        revision = os.getenv("BUILD_REVISION", "")
    except (OSError, UnicodeError):
        return None
    return revision if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) else None


@cache
def _expected_heads() -> frozenset[str]:
    return frozenset(ScriptDirectory(str(_BACKEND / "alembic")).get_heads())


async def _database_checks() -> tuple[DependencyStatus, SchemaStatus]:
    database: DependencyStatus = "unavailable"
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
                database = "ok"
                current = await connection.run_sync(
                    lambda sync: MigrationContext.configure(sync).get_current_heads()
                )
            expected = await asyncio.to_thread(_expected_heads)
    except (TimeoutError, OSError, SQLAlchemyError, CommandError, PostgresError, InterfaceError):
        return database, "unavailable" if database == "ok" else "not_checked"
    if not expected:
        return database, "unavailable"
    # Alembic returns no current heads when the version table is missing or empty.
    return database, "ok" if frozenset(current) == expected else "mismatch"


async def _redis_check() -> DependencyStatus:
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            return "ok" if await get_default_redis().ping() is True else "unavailable"
    except (TimeoutError, OSError, RedisError, ValueError):
        return "unavailable"


@router.get("/ready", responses={503: {"model": ReadinessReport}})
@limiter.exempt
async def ready(
    response: Response,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> ReadinessReport:
    """Check the running build, database migration and Redis with no business writes."""
    token = os.getenv("READINESS_TOKEN")
    if not token:
        raise HTTPException(
            status_code=404, detail="Not found", headers={"Cache-Control": "no-store"}
        )
    if credentials is None or not compare_digest(credentials.credentials.encode(), token.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid readiness token",
            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
        )

    # The shared request limiter also uses Redis. The separate token gate lets
    # this diagnostic report a Redis outage even when business requests fail closed.
    (database, schema), redis, revision = await asyncio.gather(
        _database_checks(), _redis_check(), asyncio.to_thread(_release_revision)
    )
    checks = ReadinessChecks(database=database, schema=schema, redis=redis)
    response.headers["Cache-Control"] = "no-store"
    if revision is None or (database, schema, redis) != ("ok", "ok", "ok"):
        response.status_code = 503
        return ReadinessReport(status="not_ready", revision=revision, checks=checks)
    return ReadinessReport(status="ready", revision=revision, checks=checks)
