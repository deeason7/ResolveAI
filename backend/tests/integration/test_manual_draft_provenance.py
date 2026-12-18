"""PostgreSQL preserves old drafts and enforces provenance for staff drafts."""

import uuid

import pytest
from sqlalchemy import insert, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.resolution import GuardrailStatus, Resolution
from app.models.user import User, UserRole

pytestmark = pytest.mark.postgres

_PRIOR_REVISION = "f7c5b0e3d816"


async def _create_case_and_author(engine):
    sessions = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sessions() as session:
        author = User(
            email="draft-author@example.test",
            full_name="Synthetic author",
            hashed_password="unused",
            role=UserRole.analyst,
        )
        case_id = uuid.uuid4()
        session.add(author)
        await session.exec(
            text(
                "INSERT INTO complaints (id, narrative, created_at, updated_at)"
                " VALUES (:id, 'Synthetic dispute requiring a saved draft.', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            params={"id": case_id},
        )
        await session.commit()
    return case_id, author.id


async def test_upgrade_keeps_existing_draft_and_refuses_to_discard_new_authorship(
    postgres_database,
):
    await postgres_database.upgrade(_PRIOR_REVISION)
    engine = postgres_database.engine
    case_id, author_id = await _create_case_and_author(engine)
    prior_id = uuid.uuid4()
    prior_text = "Exact pre-upgrade draft."
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO resolutions"
                " (id, complaint_id, version, draft_text, guardrail_status, created_at, updated_at)"
                " VALUES (:id, :case, 1, :draft, 'passed', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {"id": prior_id, "case": case_id, "draft": prior_text},
        )

    await postgres_database.upgrade()
    sessions = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sessions() as session:
        prior = await session.get(Resolution, prior_id)
        assert (prior.author_id, prior.author_reason, prior.draft_text, prior.guardrail_status) == (
            None,
            None,
            prior_text,
            GuardrailStatus.passed,
        )
        manual = Resolution(
            complaint_id=case_id,
            version=2,
            draft_text="  Exact staff draft.\n",
            author_id=author_id,
            author_reason="Prepared from the reviewer's notes.",
        )
        session.add(manual)
        await session.commit()
        revision = await session.scalar(text("SELECT version_num FROM alembic_version"))

    with pytest.raises(pytest.fail.Exception, match="Refusing to remove manual draft authorship"):
        await postgres_database.downgrade(_PRIOR_REVISION)
    async with sessions() as session:
        assert await session.scalar(text("SELECT version_num FROM alembic_version")) == revision
        restored = await session.get(Resolution, manual.id)
        assert (restored.author_id, restored.author_reason, restored.draft_text) == (
            author_id,
            manual.author_reason,
            manual.draft_text,
        )


async def test_database_rejects_partial_manual_authorship_and_claimed_automation(pg_engine):
    case_id, author_id = await _create_case_and_author(pg_engine)
    invalid_rows = [
        ({"author_id": author_id, "author_reason": None}, "23514"),
        ({"author_id": None, "author_reason": "Unattributed"}, "23514"),
        ({"author_id": author_id, "author_reason": " "}, "23514"),
        (
            {
                "author_id": author_id,
                "author_reason": "Claims automation",
                "guardrail_status": GuardrailStatus.passed,
            },
            "23514",
        ),
        (
            {
                "author_id": author_id,
                "author_reason": "Unknown provenance",
                "legacy_provenance": True,
            },
            "23514",
        ),
        ({"author_id": uuid.uuid4(), "author_reason": "Unknown author"}, "23503"),
    ]
    async with pg_engine.begin() as conn:
        for values, sqlstate in invalid_rows:
            row = Resolution(
                complaint_id=case_id, draft_text="Database constraint fixture.", **values
            )
            with pytest.raises(IntegrityError) as caught:
                async with conn.begin_nested():
                    await conn.execute(insert(Resolution.__table__).values(**row.model_dump()))
            assert caught.value.orig.sqlstate == sqlstate
