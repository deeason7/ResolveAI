"""Exercise read-only cutover inventory with synthetic Redis streams."""

from collections.abc import AsyncIterator

import fakeredis.aioredis
import pytest
import pytest_asyncio

from app.services.legacy_queue_inventory import inventory_stream

STREAM = "synthetic:resolution"
GROUP = "synthetic-resolvers"
COMPLAINT_ID = "2a08f0ad-7fca-42a5-b4b0-6be955876af5"
PAYLOAD = {
    "complaint_id": COMPLAINT_ID.upper(),
    "expected_case_version": "4",
    "input_revision": "2",
}


@pytest_asyncio.fixture
async def redis_client() -> AsyncIterator[fakeredis.aioredis.FakeRedis]:
    async with fakeredis.aioredis.FakeRedis(decode_responses=True) as redis:
        yield redis


async def test_separates_and_pages_unread_and_pending_without_consuming_either(redis_client):
    for message_id in ("100-1", "100-2", "100-10", "101-0", "102-0"):
        await redis_client.xadd(STREAM, PAYLOAD, id=message_id)
    await redis_client.xgroup_create(STREAM, GROUP, id="0-0")
    await redis_client.xreadgroup(GROUP, "old-worker", {STREAM: ">"}, count=3)
    await redis_client.xack(STREAM, GROUP, "100-2")
    assert await redis_client.xtrim(STREAM, minid="100-2") == 1

    stream_before = await redis_client.xrange(STREAM)
    groups_before = await redis_client.xinfo_groups(STREAM)

    unread = await inventory_stream(
        redis_client, stream=STREAM, group=GROUP, mode="unread", limit=1, after="100-2"
    )
    assert unread["stream_exists"] and unread["group_exists"]
    assert (unread["stream"], unread["group"], unread["mode"]) == (STREAM, GROUP, "unread")
    assert unread["last_delivered_id"] == "100-10"
    assert unread["entries"] == [
        {
            "message_id": "101-0",
            "complaint_id": COMPLAINT_ID,
            "case_version": 4,
            "input_revision": 2,
            "has_feedback": False,
            "payload_state": "valid",
        }
    ]
    assert unread["next_after"] == "101-0"
    more_unread = await inventory_stream(
        redis_client, stream=STREAM, group=GROUP, mode="unread", limit=1, after=unread["next_after"]
    )
    assert [entry["message_id"] for entry in more_unread["entries"]] == ["102-0"]
    assert more_unread["next_after"] is None

    pending = await inventory_stream(
        redis_client, stream=STREAM, group=GROUP, mode="pending", limit=1
    )
    assert pending["last_delivered_id"] == "100-10"
    assert pending["entries"] == [
        {
            "message_id": "100-1",
            "complaint_id": None,
            "case_version": None,
            "input_revision": None,
            "has_feedback": False,
            "payload_state": "missing",
        }
    ]
    assert pending["next_after"] == "100-1"
    more_pending = await inventory_stream(
        redis_client,
        stream=STREAM,
        group=GROUP,
        mode="pending",
        limit=1,
        after=pending["next_after"],
    )
    assert [entry["message_id"] for entry in more_pending["entries"]] == ["100-10"]
    assert more_pending["entries"][0]["payload_state"] == "valid"
    assert more_pending["next_after"] is None

    assert await redis_client.xrange(STREAM) == stream_before
    assert await redis_client.xinfo_groups(STREAM) == groups_before
    deliveries = await redis_client.xpending_range(STREAM, GROUP, "-", "+", count=10)
    assert [
        (entry["message_id"], entry["consumer"], entry["times_delivered"]) for entry in deliveries
    ] == [
        ("100-1", "old-worker", 1),
        ("100-10", "old-worker", 1),
    ]


async def test_reports_only_safe_metadata_for_valid_and_malformed_payloads(redis_client):
    await redis_client.xadd(
        STREAM,
        {**PAYLOAD, "feedback": "Synthetic reviewer text", "arbitrary": "Synthetic private text"},
        id="100-1",
    )
    await redis_client.xadd(
        STREAM,
        {**PAYLOAD, "complaint_id": "synthetic malformed ID"},
        id="100-2",
    )
    await redis_client.xadd(
        STREAM,
        {**PAYLOAD, "expected_case_version": "0", "input_revision": "synthetic malformed revision"},
        id="100-10",
    )
    await redis_client.xgroup_create(STREAM, GROUP, id="0-0")

    report = await inventory_stream(
        redis_client, stream=STREAM, group=GROUP, mode="unread", limit=3
    )

    good, invalid_id, invalid_versions = report["entries"]
    assert good["payload_state"] == "valid"
    assert good["complaint_id"] == COMPLAINT_ID
    assert good["has_feedback"] is True
    assert invalid_id["payload_state"] == "invalid_complaint_id"
    assert invalid_id["complaint_id"] is None
    assert invalid_versions["payload_state"] == "invalid_versions"
    assert invalid_versions["case_version"] is None
    assert invalid_versions["input_revision"] is None
    assert report["next_after"] is None
    for value in (
        "Synthetic reviewer text",
        "Synthetic private text",
        "synthetic malformed ID",
        "synthetic malformed revision",
    ):
        assert value not in repr(report)


@pytest.mark.parametrize("mode", ["unread", "pending"])
async def test_reports_absent_stream(redis_client, mode):
    report = await inventory_stream(redis_client, stream=STREAM, group=GROUP, mode=mode, limit=2)

    assert report["stream_exists"] is False
    assert report["group_exists"] is False
    assert report["last_delivered_id"] is None
    assert report["entries"] == []
    assert report["next_after"] is None
    assert not await redis_client.exists(STREAM)


@pytest.mark.parametrize(("mode", "expected_ids"), [("unread", ["100-1"]), ("pending", [])])
async def test_reports_absent_group_without_using_another_groups_cursor(
    redis_client, mode, expected_ids
):
    await redis_client.xadd(STREAM, PAYLOAD, id="100-1")
    await redis_client.xgroup_create(STREAM, "unrelated-group", id="$")

    report = await inventory_stream(redis_client, stream=STREAM, group=GROUP, mode=mode, limit=2)

    assert report["stream_exists"] is True
    assert report["group_exists"] is False
    assert report["last_delivered_id"] is None
    assert [entry["message_id"] for entry in report["entries"]] == expected_ids
    assert report["next_after"] is None
    assert [group["name"] for group in await redis_client.xinfo_groups(STREAM)] == [
        "unrelated-group"
    ]
