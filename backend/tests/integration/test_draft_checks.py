"""A draft's recorded checks survive upgrade, immutable review and restore."""

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.audit_log import AuditLog
from app.models.complaint import Complaint, ComplaintStatus
from app.models.resolution import GuardrailStatus, Resolution
from app.models.review_event import ReviewEvent
from app.schemas.resolution import ResolutionExportRequest
from app.services.case_transitions import review_revision
from app.services.references import CREDIT_REPORT
from app.services.resolution_export import prepare_approved_export
from tests.integration.test_manual_draft_provenance import _create_case_and_author
from tests.test_backup_state import backup_state

pytestmark = pytest.mark.postgres

PRIOR = "d3b7c2e4a891"
CHECKS = {
    "structural": "passed",
    "content_safety": "passed",
    "regulatory_accuracy": "passed",
    "sources": [CREDIT_REPORT.model_dump(mode="json")],
    "tone": "passed",
}


async def test_old_and_new_drafts_keep_distinct_evidence_after_restore(postgres_database, tmp_path):
    await postgres_database.upgrade(PRIOR)
    engine = postgres_database.engine
    case_id, reviewer_id = await _create_case_and_author(engine)
    previous_id = uuid.uuid4()
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO resolutions"
                " (id, complaint_id, version, draft_text, guardrail_status, created_at, updated_at)"
                " VALUES (:id, :case, 1, 'Earlier text', 'passed', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {"id": previous_id, "case": case_id},
        )
    await postgres_database.upgrade()
    sessions = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sessions() as session:
        previous = await session.get(Resolution, previous_id)
        assert previous.draft_text == "Earlier text"
        assert previous.guardrail_checks is None
        case = await session.get(Complaint, case_id)
        case.status = ComplaintStatus.draft_ready
        checked = Resolution(
            complaint_id=case_id,
            version=2,
            draft_text="Review — " + CREDIT_REPORT.citation.label + "\n",
            guardrail_status=GuardrailStatus.passed,
            guardrail_checks=CHECKS,
        )
        session.add(checked)
        await session.flush()
        _, _, event = await review_revision(
            session, case_id, checked.id, case.case_version, reviewer_id, action="approved"
        )
        await session.commit()
        content, _ = await prepare_approved_export(
            session,
            case_id,
            reviewer_id,
            ResolutionExportRequest(
                resolution_id=checked.id, expected_case_version=case.case_version
            ),
        )
        await session.commit()
        assert content == checked.draft_text.encode("utf-8")
        revision = await session.scalar(text("SELECT version_num FROM alembic_version"))

    archive = tmp_path / "checks"
    await backup_state.export_state(archive, db_engine=engine)
    await postgres_database.reset()
    await postgres_database.upgrade()
    await backup_state.restore_state(archive, db_engine=engine)
    async with sessions() as session:
        assert await session.scalar(
            text("SELECT guardrail_checks IS NULL FROM resolutions WHERE id = :id"),
            {"id": previous_id},
        )
        restored = await session.get(Resolution, checked.id)
        assert restored.draft_text == checked.draft_text
        assert restored.guardrail_checks == CHECKS
        export = (
            await session.exec(select(AuditLog).where(AuditLog.event == "resolution_exported"))
        ).one()
        assert export.metadata_["resolution_id"] == str(restored.id)
        assert export.metadata_["draft_sha256"] == event.draft_sha256
        assert export.metadata_["sources"] == CHECKS["sources"]
        assert (await session.get(ReviewEvent, event.id)).resolution_id == restored.id
        with pytest.raises(DBAPIError, match="saved drafts are immutable"):
            await session.exec(
                text("UPDATE resolutions SET guardrail_checks = NULL WHERE id = :id"),
                params={"id": restored.id},
            )

    with pytest.raises(pytest.fail.Exception, match="Refusing to remove recorded draft checks"):
        await postgres_database.downgrade(PRIOR)
    async with sessions() as session:
        assert await session.scalar(text("SELECT version_num FROM alembic_version")) == revision
        assert (await session.get(Resolution, checked.id)).guardrail_checks == CHECKS


async def test_manual_draft_cannot_claim_check_evidence(pg_engine, pg_sessionmaker):
    case_id, author_id = await _create_case_and_author(pg_engine)
    async with pg_sessionmaker() as session:
        session.add(
            Resolution(
                complaint_id=case_id,
                author_id=author_id,
                author_reason="Manually prepared.",
                draft_text="This text never went through automated checks.",
                guardrail_checks=CHECKS,
            )
        )
        with pytest.raises(IntegrityError, match="ck_resolution_check_source"):
            await session.commit()


async def test_downgrade_waits_for_an_inflight_draft_before_checking_for_evidence(
    pg_engine, postgres_database
):
    import asyncio

    case_id, _ = await _create_case_and_author(pg_engine)
    sessions = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
    async with sessions() as writer, pg_engine.connect() as observer:
        draft = Resolution(
            complaint_id=case_id,
            draft_text=CREDIT_REPORT.citation.label,
            guardrail_status=GuardrailStatus.passed,
            guardrail_checks=CHECKS,
        )
        writer.add(draft)
        await writer.flush()
        migration = asyncio.create_task(postgres_database.downgrade(PRIOR))
        try:
            # Observe the actual DDL lock request before committing the writer.
            async with asyncio.timeout(15):
                while not await observer.scalar(
                    text(
                        "SELECT EXISTS(SELECT 1 FROM pg_locks WHERE relation='resolutions'::regclass "
                        "AND mode='AccessExclusiveLock' AND NOT granted)"
                    )
                ):
                    if migration.done():
                        await migration
                        pytest.fail("Downgrade did not wait for the draft")
                    await asyncio.sleep(0.02)
            await writer.commit()
        finally:
            await writer.rollback()
            with pytest.raises(
                pytest.fail.Exception, match="Refusing to remove recorded draft checks"
            ):
                await migration
    async with sessions() as session:
        assert (await session.get(Resolution, draft.id)).guardrail_checks == CHECKS


async def test_downgrade_with_only_unknown_checks_preserves_the_draft(pg_engine, postgres_database):
    case_id, _ = await _create_case_and_author(pg_engine)
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO resolutions (id, complaint_id, version, draft_text, guardrail_status, created_at, updated_at) "
                "VALUES (:id, :case, 1, 'Legacy draft', 'passed', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {"id": uuid.uuid4(), "case": case_id},
        )
    await postgres_database.downgrade(PRIOR)
    async with pg_engine.connect() as conn:
        assert await conn.scalar(text("SELECT version_num FROM alembic_version")) == PRIOR
        assert await conn.scalar(text("SELECT draft_text FROM resolutions")) == "Legacy draft"
    await postgres_database.upgrade()
    async with pg_engine.connect() as conn:
        assert await conn.scalar(text("SELECT guardrail_checks IS NULL FROM resolutions"))
