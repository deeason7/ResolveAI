"""Run only in the disposable Space image fixture started by check_space_runtime.sh."""

import asyncio
import hashlib
import os
import re
import signal
import sys
from pathlib import Path
from uuid import UUID

import asyncpg
import httpx

DRAFTS = ["First response.", "We reviewed the café receipt.\nThank you.\n"]
REASON = "Synthetic duplicate fee review"


def worker_pid() -> int | None:
    workers = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"app.workers.hosted" in path.read_bytes().split(b"\x00"):
                workers.append(int(path.parent.name))
        except FileNotFoundError:
            continue
    if len(workers) > 1:
        raise AssertionError("Expected a single hosted worker")
    return workers[0] if workers else None


async def wait_for_job(db, case_id, status, attempt):
    async with asyncio.timeout(45):
        while True:
            job = await db.fetchrow(
                "SELECT id, lease_token, status, attempts, last_error_code FROM jobs "
                "WHERE complaint_id = $1 AND kind = 'classification'",
                case_id,
            )
            if job and job["status"] == status and job["attempts"] == attempt:
                return job
            await asyncio.sleep(0.2)


async def interrupt_classification(client, db):
    from app.database import AsyncSessionLocal
    from app.services.jobs import lock_owned_job

    # Pause only until the test holds the case lock. Both workers can commit
    # their claims, but neither can publish a result while the lock is held.
    original = worker_pid()
    assert original is not None, "Hosted worker missing"
    async with db.transaction():
        os.kill(original, signal.SIGSTOP)
        try:
            async with asyncio.timeout(5):
                while Path(f"/proc/{original}/stat").read_text().split()[2] != "T":
                    await asyncio.sleep(0.05)
            submitted = await client.post("/complaints/", json={"narrative": REASON})
            assert submitted.status_code == 201, submitted.status_code
            case_id = UUID(submitted.json()["id"])
            await db.execute("SELECT id FROM complaints WHERE id = $1 FOR UPDATE", case_id)
        finally:
            os.kill(original, signal.SIGCONT)
        first = await wait_for_job(db, case_id, "running", 1)
        os.kill(original, signal.SIGKILL)
        replacement = await wait_for_job(db, case_id, "running", 2)
        assert worker_pid() not in (None, original)
        assert first["id"] == replacement["id"]
        assert first["lease_token"] != replacement["lease_token"]
        async with AsyncSessionLocal() as session:
            assert await lock_owned_job(session, first["id"], first["lease_token"]) is None

    # No provider is configured. The replacement must record the real failure.
    failed = await wait_for_job(db, case_id, "failed", 2)
    assert failed["last_error_code"] == "providers_unavailable"
    print("Worker replaced, abandoned job reclaimed and stale lease rejected")
    return case_id


async def finish_case(client, case_id):
    path = f"/resolutions/{case_id}"
    case = (await client.get(f"/complaints/{case_id}")).raise_for_status().json()
    assert case["classification_outcome"] == "unavailable"
    manual = await client.patch(
        f"/complaints/{case_id}/classification",
        json={
            "expected_case_version": case["case_version"],
            "sentiment": "negative",
            "intent": "dispute_resolution",
            "urgency": 3,
            "reason": REASON,
        },
    )
    version = manual.raise_for_status().json()["case_version"]
    base = None
    for revision, body in enumerate(DRAFTS, 1):
        saved = await client.post(
            path + "/manual",
            json={
                "expected_case_version": version,
                "base_resolution_id": base,
                "draft_text": body,
                "reason": REASON,
            },
        )
        draft = saved.raise_for_status().json()
        assert draft["version"] == revision and draft["draft_text"] == body
        base, version = draft["id"], draft["case_version"]
        if revision == 1:
            stale = {"resolution_id": base, "expected_case_version": version}

    identity = {"resolution_id": base, "expected_case_version": version}
    assert (await client.post(path + "/approve", json=identity)).status_code == 409
    # A current case version must not authorize the previous draft, or vice versa.
    for field in ("resolution_id", "expected_case_version"):
        wrong = {**identity, field: stale[field], "confirm_manual_review": True}
        assert (await client.post(path + "/approve", json=wrong)).status_code == 409
    approved = await client.post(
        path + "/approve", json={**identity, "confirm_manual_review": True}
    )
    decision = approved.raise_for_status().json()
    assert decision["resolution_id"] == base and decision["version"] == 2
    identity["expected_case_version"] = decision["case_version"]
    export = await client.post(path + "/export", json=identity)
    assert export.raise_for_status().content == DRAFTS[-1].encode()
    delivery = await client.post(path + "/simulate-delivery", json={**identity, "reason": REASON})
    identity["expected_case_version"] = delivery.raise_for_status().json()["case_version"]
    closed = await client.post(
        path + "/close-case", json={**identity, "reason": REASON, "outcome": "unknown"}
    )
    assert closed.raise_for_status().json()["closed_at"]
    print(
        "Manual triage, two revisions, exact approval, export, simulated delivery and closure passed"
    )


async def verify_records(db):
    (case,) = await db.fetch(
        "SELECT id, classification_source, status, outcome, response_delivered_at, closed_at "
        "FROM complaints"
    )
    assert case["classification_source"] == "manual" and case["status"] == "response_approved"
    assert case["outcome"] == "unknown" and case["closed_at"] >= case["response_delivered_at"]
    revisions = await db.fetch(
        "SELECT id, draft_text FROM resolutions WHERE complaint_id = $1 ORDER BY version",
        case["id"],
    )
    assert [r["draft_text"] for r in revisions] == DRAFTS
    (decision,) = await db.fetch(
        "SELECT id, resolution_id, draft_sha256 FROM review_events "
        "WHERE complaint_id = $1 AND action = 'approved'",
        case["id"],
    )
    assert decision["resolution_id"] == revisions[-1]["id"]
    assert decision["draft_sha256"] == hashlib.sha256(DRAFTS[-1].encode()).hexdigest()
    events = await db.fetch(
        "SELECT event FROM audit_logs WHERE metadata->>'complaint_id' = $1 "
        "AND metadata->>'review_event_id' = $2 AND metadata->>'resolution_id' = $3 "
        "AND metadata->>'draft_sha256' = $4",
        str(case["id"]),
        str(decision["id"]),
        str(decision["resolution_id"]),
        decision["draft_sha256"],
    )
    assert sorted(row["event"] for row in events) == [
        "case_closed",
        "case_delivery_simulated",
        "resolution_exported",
    ]
    (job,) = await db.fetch(
        "SELECT attempts, status, last_error_code FROM jobs "
        "WHERE complaint_id = $1 AND kind = 'classification'",
        case["id"],
    )
    assert tuple(job) == (2, "failed", "providers_unavailable")
    print("Verified case, reviewed bytes, outcome, audit trail and job history")


async def main(mode):
    target = os.environ["DATABASE_URL"]
    if (
        not __debug__
        or not Path("/.dockerenv").exists()
        or not re.fullmatch(
            r"postgresql\+asyncpg://fixture:fixture@resolveai-check-\d+-\d+-pg:5432/fixture", target
        )
        or os.environ.get("LLM_SKIP_LOCAL") != "true"
        or mode not in ("exercise", "verify")
    ):
        raise SystemExit("This check requires the isolated Space test container")
    db = await asyncpg.connect(target.replace("postgresql+asyncpg:", "postgresql:"), timeout=5)
    try:
        if mode == "exercise":
            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:7860/api/v1", timeout=10
            ) as client:
                login = await client.post(
                    "/auth/login",
                    json={"email": "analyst@example.com", "password": "disposable-analyst-only"},
                )
                token = login.raise_for_status().json()["access_token"]
                client.headers["Authorization"] = f"Bearer {token}"
                case_id = await interrupt_classification(client, db)
                await finish_case(client, case_id)
        await verify_records(db)
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
