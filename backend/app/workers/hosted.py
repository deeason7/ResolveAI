"""Drain durable work in one Space process and leave PostgreSQL idle between jobs."""

import asyncio
import logging
import signal
from contextlib import suppress
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from app.config import Settings, settings
from app.database import AsyncSessionLocal
from app.services.classifier import Classifier
from app.services.jobs import next_job_delay
from app.workers.classification_worker import ClassificationWorker
from app.workers.durable import DurableWorker, failure_code
from app.workers.index_worker import IndexWorker
from app.workers.resolution_worker import ResolutionWorker

logger = logging.getLogger(__name__)
_ROUNDS_PER_BATCH = 8
_FAILED_DRAIN_RETRY_SECONDS = 30.0


class HostedWorker:
    def __init__(
        self,
        workers: tuple[DurableWorker, ...],
        wake_file: Path,
        *,
        config: Settings = settings,
        session_factory: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
    ) -> None:
        self.workers = workers
        self.wake_file = wake_file
        self.config = config
        self.session_factory = session_factory
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        delay = 0.0
        short_retry_used = False
        logger.info("Hosted worker ready. Catch-up interval: %gs", self.config.job_catchup_seconds)
        while await self._wait_for_work(delay):
            try:
                delay = await self.drain()
            except Exception as exc:
                logger.warning("Hosted job drain failed: %s", failure_code(exc))
                delay = min(_FAILED_DRAIN_RETRY_SECONDS, self.config.job_catchup_seconds)
                short_retry_used = False
                continue
            if delay == 0.0:
                # A claim may skip a contended row. Allow one quick retry and
                # then fall back to catch-up instead of querying a stuck row.
                delay = (
                    self.config.job_catchup_seconds
                    if short_retry_used
                    else self.config.job_poll_seconds
                )
                short_retry_used = not short_retry_used
            else:
                short_retry_used = False

    async def _wait_for_work(self, delay: float) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + delay
        while not self._stop.is_set():
            try:
                # Consume before any database claim. A commit racing the drain
                # is seen by this drain or leaves a signal for the next one.
                self.wake_file.unlink()
                return True
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Could not consume job wake signal. Waiting for scheduled drain")
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), max(0.0, deadline - loop.time()))
                return not self._stop.is_set()
            remaining = deadline - loop.time()
            if remaining <= 0:
                return True
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), min(1.0, remaining))
        return False

    async def drain(self) -> float:
        """Process a bounded batch and return the delay until the next drain."""
        for _ in range(_ROUNDS_PER_BATCH):
            processed = False
            for worker in self.workers:
                if self._stop.is_set():
                    return self.config.job_catchup_seconds
                if await worker.run_once():
                    processed = True
            if not processed:
                async with self.session_factory() as session:
                    delay = await next_job_delay(session)
                if delay is None:
                    return self.config.job_catchup_seconds
                return min(delay, self.config.job_catchup_seconds)
        # A full batch had real work. Yield between batches and continue draining.
        return self.config.job_poll_seconds


async def main() -> None:
    logging.basicConfig(level=settings.log_level)
    if settings.job_wake_file is None:
        raise RuntimeError("JOB_WAKE_FILE is required for the hosted job worker")
    worker = HostedWorker(
        (ClassificationWorker(Classifier()), ResolutionWorker(), IndexWorker()),
        settings.job_wake_file,
    )
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, worker.request_stop)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
