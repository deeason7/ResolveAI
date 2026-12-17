"""Coalesce committed job notifications within a single hosted container."""

import logging

from sqlalchemy import event
from sqlalchemy.orm import Session, SessionTransaction
from sqlmodel.ext.asyncio.session import AsyncSession

from app.config import settings

logger = logging.getLogger(__name__)
_PENDING_WAKE = "resolveai.pending_job_wake"


def wake_after_commit(session: AsyncSession) -> None:
    if settings.job_wake_file is None:
        return
    sync_session = session.sync_session
    transaction = sync_session.get_nested_transaction() or sync_session.get_transaction()
    if transaction is not None:
        sync_session.info.setdefault(_PENDING_WAKE, set()).add(transaction)


@event.listens_for(Session, "after_commit")
def _signal_committed_work(session: Session) -> None:
    pending = session.info.get(_PENDING_WAKE)
    transaction = session.get_nested_transaction() or session.get_transaction()
    if not pending or transaction not in pending:
        return
    if transaction.parent is not None:
        pending.add(transaction.parent)
        return
    wake_file = settings.job_wake_file
    if wake_file is not None:
        try:
            wake_file.touch(mode=0o600)
        except OSError:
            # The transaction is already durable. The periodic catch-up finds it.
            logger.warning("Could not signal committed job work")


@event.listens_for(Session, "after_transaction_end")
def _discard_transaction(session: Session, transaction: SessionTransaction) -> None:
    pending = session.info.get(_PENDING_WAKE)
    if pending is not None:
        pending.discard(transaction)
        if not pending:
            session.info.pop(_PENDING_WAKE, None)
