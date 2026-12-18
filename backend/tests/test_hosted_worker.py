"""Verify commit-triggered wakes and idle scheduling without external providers."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import DateTime, literal

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.complaint import Complaint
from app.models.job import Job, JobKind, JobStatus
from app.services import jobs
from app.workers.durable import DurableWorker
from app.workers.hosted import HostedWorker


@pytest.fixture
def wake_file(tmp_path, monkeypatch):
    marker = tmp_path / "jobs.pending"
    monkeypatch.setattr(settings, "job_wake_file", marker)
    return marker


@pytest_asyncio.fixture
async def sessions(client):
    return AsyncSessionLocal


async def enqueue(session):
    case = Complaint(narrative="Synthetic hosted job")
    session.add(case)
    return await jobs.enqueue_job(session, case, JobKind.classification)


async def test_enqueue_only_wakes_worker_after_commit_and_stays_deduplicated(sessions, wake_file):
    async with sessions() as session:
        await enqueue(session)
        assert not wake_file.exists()
        await session.rollback()
        await session.commit()
        assert not wake_file.exists()

        original = await enqueue(session)
        assert not wake_file.exists()
        await session.commit()
        assert wake_file.exists()
        wake_file.unlink()

        case = await session.get(Complaint, original.complaint_id)
        assert (await jobs.enqueue_job(session, case, original.kind)).id == original.id
        await session.commit()
        assert not wake_file.exists()


@pytest.mark.parametrize("commit", [True, False])
async def test_savepoint_carries_only_committed_work_to_outer_commit(sessions, wake_file, commit):
    async with sessions() as session:
        # Start a real outer transaction before the savepoint on SQLite.
        session.add(Complaint(narrative="Existing transaction"))
        await session.flush()
        savepoint = await session.begin_nested()
        await enqueue(session)
        if commit:
            await savepoint.commit()
        else:
            await savepoint.rollback()
        assert not wake_file.exists()
        await session.commit()
        assert wake_file.exists() is commit


async def test_wake_write_error_preserves_committed_job(sessions, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "job_wake_file", tmp_path / "missing-directory" / "jobs.pending")
    async with sessions() as session:
        original = await enqueue(session)
        await session.commit()
    async with sessions() as session:
        assert (await session.get(Job, original.id)).status == JobStatus.queued


async def test_operator_retry_signals_only_when_new_generation_commits(sessions, wake_file):
    async with sessions() as session:
        await enqueue(session)
        await session.commit()
        owned = await jobs.claim_job(session, JobKind.classification)
        jobs.fail_job(owned, "invalid_input", retryable=False)
        await session.commit()
        wake_file.unlink()

        for expect_signal in (True, False):
            await jobs.retry_job(
                session, owned.id, expected_attempts=1, expected_retry_generation=0
            )
            assert not wake_file.exists()
            await session.commit()
            assert wake_file.exists() is expect_signal
            wake_file.unlink(missing_ok=True)


class CompletingWorker(DurableWorker):
    kind = JobKind.classification

    async def process_job(self, job: Job) -> None:
        async with self.session_factory() as session:
            owned = await jobs.lock_owned_job(session, job.id, job.lease_token)
            jobs.complete_job(owned)
            await session.commit()


async def test_drain_uses_next_retry_and_expired_lease_even_without_wake(
    sessions, wake_file, monkeypatch
):
    now = datetime(2026, 1, 1)
    monkeypatch.setattr(jobs, "_database_clock", lambda _: literal(now, type_=DateTime()))
    worker = CompletingWorker(session_factory=sessions)
    runner = HostedWorker((worker,), wake_file, session_factory=sessions)

    async with sessions() as session:
        active = await enqueue(session)
        await jobs.claim_job(session, JobKind.classification, lease_seconds=5)
        queued = await enqueue(session)
        queued.next_attempt_at = now + timedelta(seconds=10)
        await session.commit()
    wake_file.unlink()

    assert await runner.drain() == 5
    now += timedelta(seconds=5)
    assert await runner.drain() == 5
    async with sessions() as session:
        reclaimed = await session.get(Job, active.id)
        assert reclaimed.status == JobStatus.succeeded
        assert reclaimed.attempts == 2

    now += timedelta(seconds=5)
    assert await runner.drain() == settings.job_catchup_seconds
    async with sessions() as session:
        assert (await session.get(Job, queued.id)).status == JobStatus.succeeded


async def test_local_wake_interrupts_idle_wait_and_coalesces_signals(wake_file, monkeypatch):
    runner = HostedWorker((), wake_file)
    first_drain = asyncio.Event()
    drains = 0

    async def drain():
        nonlocal drains
        drains += 1
        if drains == 1:
            first_drain.set()
        else:
            runner.request_stop()
        return settings.job_catchup_seconds

    monkeypatch.setattr(runner, "drain", drain)
    task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(first_drain.wait(), timeout=5)
        wake_file.touch()
        wake_file.touch()
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    finally:
        runner.request_stop()
        await task
    assert drains == 2
    assert not wake_file.exists()


async def test_busy_work_drains_in_bounded_rounds_across_job_kinds(wake_file, monkeypatch):
    workers = tuple(CompletingWorker() for _ in range(3))
    visits = []

    def finish_one_job(kind):
        async def process():
            visits.append(kind)
            return True

        return process

    kinds = tuple(JobKind)
    for worker, kind in zip(workers, kinds, strict=True):
        monkeypatch.setattr(worker, "run_once", finish_one_job(kind))

    runner = HostedWorker(workers, wake_file)
    assert await runner.drain() == settings.job_poll_seconds
    assert visits == list(kinds) * 8


async def test_due_but_unclaimable_work_falls_back_to_sparse_catchup(wake_file, monkeypatch):
    runner = HostedWorker((), wake_file)
    wait_for_work = AsyncMock(side_effect=[True, True, False])
    monkeypatch.setattr(runner, "_wait_for_work", wait_for_work)
    monkeypatch.setattr(runner, "drain", AsyncMock(return_value=0.0))

    await runner.run()

    assert [call.args[0] for call in wait_for_work.await_args_list] == [
        0.0,
        settings.job_poll_seconds,
        settings.job_catchup_seconds,
    ]


async def test_failed_drain_retries_before_idle_catchup(wake_file, monkeypatch):
    runner = HostedWorker((), wake_file)
    wait_for_work = AsyncMock(side_effect=[True, True, True, False])
    monkeypatch.setattr(runner, "_wait_for_work", wait_for_work)
    monkeypatch.setattr(
        runner,
        "drain",
        AsyncMock(side_effect=[ConnectionError, ConnectionError, settings.job_catchup_seconds]),
    )

    await runner.run()

    assert [call.args[0] for call in wait_for_work.await_args_list] == [
        0.0,
        30.0,
        30.0,
        settings.job_catchup_seconds,
    ]
