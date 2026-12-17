"""Read-only inventory of legacy Redis stream work and database case state."""

import argparse
import asyncio
import json
import sys
import uuid
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import and_, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import Complaint, ComplaintStatus
from app.models.job import Job, JobKind
from app.services.case_transitions import message_versions

MAX_PAGE_SIZE = 500
INVENTORY_STATUSES = (
    ComplaintStatus.pending,
    ComplaintStatus.escalated,
    ComplaintStatus.agent_triggered,
)


def page_size(limit: int) -> int:
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}")
    return limit


def stream_id(value: str) -> tuple[int, int]:
    parts = value.split("-")
    if len(parts) != 2 or any(
        not part.isascii() or not part.isdecimal() or len(part) > 20 for part in parts
    ):
        raise ValueError("cursor must be a Redis stream ID (milliseconds-sequence)")
    milliseconds, sequence = map(int, parts)
    if max(milliseconds, sequence) >= 2**64:
        raise ValueError("cursor exceeds the Redis stream ID range")
    return milliseconds, sequence


def entry_summary(message_id: str, fields: dict[str, str] | None) -> dict:
    complaint_id = None
    versions = None
    if fields is None:
        state = "missing"
    else:
        versions = message_versions(fields)
        try:
            complaint_id = str(uuid.UUID(fields.get("complaint_id", "")))
        except ValueError:
            state = "invalid_complaint_id"
        else:
            if versions:
                state = "valid"
            elif "expected_case_version" not in fields and "input_revision" not in fields:
                state = "unversioned"
            else:
                state = "invalid_versions"
    return {
        "message_id": message_id,
        "complaint_id": complaint_id,
        "case_version": versions[0] if versions else None,
        "input_revision": versions[1] if versions else None,
        "has_feedback": bool(fields and fields.get("feedback")),
        "payload_state": state,
    }


async def inventory_stream(
    redis: Redis,
    *,
    stream: str,
    group: str,
    mode: Literal["unread", "pending"],
    limit: int,
    after: str | None = None,
) -> dict:
    """Use read commands only so inspection leaves the consumer group untouched."""
    count = page_size(limit) + 1
    if mode not in {"unread", "pending"}:
        raise ValueError("mode must be unread or pending")
    cursor = stream_id(after) if after is not None else (0, 0)
    exists = bool(await redis.exists(stream))
    groups = await redis.xinfo_groups(stream) if exists else []
    group_info = next((info for info in groups if info["name"] == group), None)
    last_delivered = group_info["last-delivered-id"] if group_info else None
    rows: list[tuple[str, dict[str, str] | None]] = []

    if exists and mode == "unread":
        if last_delivered is not None:
            cursor = max(cursor, stream_id(last_delivered))
        start = f"({cursor[0]}-{cursor[1]}"
        rows = await redis.xrange(stream, min=start, count=count)
    elif group_info is not None and mode == "pending":
        start = f"({cursor[0]}-{cursor[1]}" if after is not None else "-"
        pending = await redis.xpending_range(stream, group, start, "+", count)
        message_ids = [item["message_id"] for item in pending]
        async with redis.pipeline(transaction=False) as pipeline:
            for message_id in message_ids:
                pipeline.xrange(stream, min=message_id, max=message_id, count=1)
            payloads = await pipeline.execute()
        rows = [
            (message_id, payload[0][1] if payload else None)
            for message_id, payload in zip(message_ids, payloads, strict=True)
        ]

    return {
        "stream": stream,
        "group": group,
        "mode": mode,
        "stream_exists": exists,
        "group_exists": group_info is not None,
        "last_delivered_id": last_delivered,
        "entries": [entry_summary(message_id, fields) for message_id, fields in rows[:limit]],
        "next_after": rows[limit - 1][0] if len(rows) > limit else None,
    }


async def inventory_cases(
    session: AsyncSession, *, limit: int, after: uuid.UUID | None = None
) -> dict:
    """List case metadata and the matching current-revision job, if one exists."""
    count = page_size(limit) + 1
    statement = (
        select(
            Complaint.id,
            Complaint.case_version,
            Complaint.input_revision,
            Complaint.status,
            Complaint.classification_outcome,
            Complaint.classification_stale,
            Job.id,
            Job.status,
        )
        .outerjoin(
            Job,
            and_(
                Job.complaint_id == Complaint.id,
                Job.case_version == Complaint.case_version,
                Job.input_revision == Complaint.input_revision,
                or_(
                    and_(
                        Complaint.status == ComplaintStatus.pending,
                        Job.kind == JobKind.classification,
                    ),
                    and_(
                        Complaint.status != ComplaintStatus.pending,
                        Job.kind == JobKind.resolution,
                    ),
                ),
            ),
        )
        .where(Complaint.status.in_(INVENTORY_STATUSES))
        .order_by(Complaint.id)
        .limit(count)
    )
    if after is not None:
        statement = statement.where(Complaint.id > after)
    rows = (await session.exec(statement)).all()
    cases = []
    for case_id, version, revision, status, outcome, stale, job_id, job_status in rows[:limit]:
        kind = JobKind.classification if status == ComplaintStatus.pending else JobKind.resolution
        cases.append(
            {
                "complaint_id": str(case_id),
                "case_version": version,
                "input_revision": revision,
                "status": status.value,
                "classification_outcome": outcome.value,
                "classification_stale": stale,
                "expected_job_kind": kind.value,
                "job_id": str(job_id) if job_id else None,
                "job_status": job_status.value if job_status else None,
            }
        )
    return {
        "cases": cases,
        "next_after": cases[-1]["complaint_id"] if len(rows) > limit else None,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    stream = commands.add_parser("stream", help="read one page from a legacy Redis stream")
    stream.add_argument("kind", choices=("classification", "resolution"))
    stream.add_argument("mode", choices=("unread", "pending"))
    stream.add_argument("--after", metavar="STREAM_ID", help="stream cursor from the prior page")
    cases = commands.add_parser("cases", help="read one page of potentially stranded cases")
    cases.add_argument("--after", metavar="CASE_UUID", type=uuid.UUID)
    for command in (stream, cases):
        command.add_argument(
            "--limit", type=int, default=100, help=f"page size (1–{MAX_PAGE_SIZE})"
        )
    return result


async def main(args: argparse.Namespace) -> dict:
    if args.command == "stream":
        from app.config import settings

        stream, group = (
            (settings.classification_queue, "classifiers")
            if args.kind == "classification"
            else (settings.resolution_queue, "resolvers")
        )
        async with Redis.from_url(
            settings.redis_url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5
        ) as redis:
            return await inventory_stream(
                redis,
                stream=stream,
                group=group,
                mode=args.mode,
                limit=args.limit,
                after=args.after,
            )

    from app.database import AsyncSessionLocal, engine

    # Keep stdout parseable when the local engine defaults to SQL logging.
    engine.echo = False
    async with AsyncSessionLocal() as session:
        return await inventory_cases(session, limit=args.limit, after=args.after)


def cli() -> int:
    command = parser()
    args = command.parse_args()
    try:
        page_size(args.limit)
        if args.command == "stream" and args.after is not None:
            stream_id(args.after)
    except ValueError as exc:
        command.error(str(exc))

    try:
        report = asyncio.run(main(args))
    except (RedisError, SQLAlchemyError, OSError, ValueError) as exc:
        print(
            f"Inventory failed ({type(exc).__name__}). Check the configured target.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
