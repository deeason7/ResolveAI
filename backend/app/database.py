"""
SQLModel async database engine and session dependency.

We use SQLModel (which sits on top of SQLAlchemy) with asyncpg as the
async PostgreSQL driver. Every route that needs the DB receives a fresh
session via FastAPI's Depends() — the session is committed or rolled back
and then closed automatically when the request finishes.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.config import settings

_is_sqlite = settings.database_url.startswith("sqlite")

_engine_kwargs: dict = {"echo": settings.environment == "development"}
if _is_sqlite:
    # SQLite in-memory needs StaticPool + same-thread disabled; no pool sizing
    from sqlalchemy.pool import StaticPool

    _engine_kwargs["connect_args"] = {"check_same_thread": False}
    _engine_kwargs["poolclass"] = StaticPool
else:
    if settings.job_wake_file is not None:
        # The managed API and worker share this setting. Let idle compute suspend
        # by closing database connections at the end of requests and job phases.
        _engine_kwargs["poolclass"] = NullPool
    else:
        _engine_kwargs["pool_pre_ping"] = True
        _engine_kwargs["pool_size"] = 10
        _engine_kwargs["max_overflow"] = 20
    if settings.db_require_ssl:
        # asyncpg ignores ?sslmode=; pass ssl=True so managed Postgres (Neon)
        # connects over a verified TLS channel.
        _engine_kwargs["connect_args"] = {"ssl": True}

engine = create_async_engine(settings.database_url, **_engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,  # keep ORM objects usable after commit
)


async def init_db() -> None:
    """Create all tables that don't exist yet (used in tests / first boot)."""
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields a database session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
