"""
Complaint endpoint tests — submit / list / get / bulk-import.

Bulk-import tests monkey-patch ALLOWED_IMPORT_ROOTS to include the
pytest tmp_path so we don't have to write into the container's
/fine_tuning mount from the test process.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.complaint import ClassificationState, ComplaintStatus
from app.models.job import Job, JobKind, JobStatus
from app.models.resolution import GuardrailStatus, Resolution
from app.models.user import UserRole

REGISTER_URL = "/api/v1/auth/register"
LOGIN_URL = "/api/v1/auth/login"
COMPLAINTS_URL = "/api/v1/complaints/"
BULK_IMPORT_URL = "/api/v1/complaints/bulk-import"

VALID_USER = {
    "email": "analyst@test.com",
    "full_name": "Test Analyst",
    "password": "securepassword123",
}
ADMIN_USER = {
    "email": "admin@test.com",
    "full_name": "Test Admin",
    "password": "securepassword123",
}
VIEWER_USER = {
    "email": "viewer@test.com",
    "full_name": "Test Viewer",
    "password": "securepassword123",
}

VALID_COMPLAINT = {
    "narrative": "I have been charged a fee that was not disclosed when I opened the account.",
    "product": "Checking account",
    "issue": "Fees",
    "company": "BigBank",
    "state": "CA",
}


# ── helpers ───────────────────────────────────────────────────────────────────


async def _register_and_token(client: AsyncClient, user: dict) -> str:
    """Register a fresh user and return their access token."""
    r = await client.post(REGISTER_URL, json=user)
    assert r.status_code == 201, r.text
    return r.json()["access_token"]


async def _set_role(email: str, role: UserRole) -> None:
    """Provision the explicit role needed by a test; registration creates viewers."""
    from app.database import engine
    from app.models.user import User

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        result = await s.exec(select(User).where(User.email == email))
        user = result.first()
        assert user is not None
        user.role = role
        s.add(user)
        await s.commit()


@pytest_asyncio.fixture()
async def analyst_token(client: AsyncClient) -> str:
    token = await _register_and_token(client, VALID_USER)
    await _set_role(VALID_USER["email"], UserRole.analyst)
    return token


@pytest_asyncio.fixture()
async def admin_token(client: AsyncClient) -> str:
    token = await _register_and_token(client, ADMIN_USER)
    await _set_role(ADMIN_USER["email"], UserRole.admin)
    return token


@pytest_asyncio.fixture()
async def viewer_token(client: AsyncClient) -> str:
    token = await _register_and_token(client, VIEWER_USER)
    await _set_role(VIEWER_USER["email"], UserRole.viewer)
    return token


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ── submit ────────────────────────────────────────────────────────────────────


class TestSubmit:
    async def test_submit_returns_201_with_id(self, client: AsyncClient, analyst_token: str):
        r = await client.post(COMPLAINTS_URL, json=VALID_COMPLAINT, headers=_auth(analyst_token))
        assert r.status_code == 201, r.text
        body = r.json()
        assert "id" in body
        assert body["narrative"] == VALID_COMPLAINT["narrative"]
        assert body["state"] == "CA"
        assert body["status"] == "pending"
        assert body["classification_outcome"] == "pending"
        assert body["classification_stale"] is False
        assert body["classification_error"] is None

    async def test_submit_requires_auth(self, client: AsyncClient):
        r = await client.post(COMPLAINTS_URL, json=VALID_COMPLAINT)
        assert r.status_code == 401

    async def test_submit_rejects_short_narrative(self, client: AsyncClient, analyst_token: str):
        body = {**VALID_COMPLAINT, "narrative": "too short"}
        r = await client.post(COMPLAINTS_URL, json=body, headers=_auth(analyst_token))
        assert r.status_code == 422

    async def test_submit_uppercases_state(self, client: AsyncClient, analyst_token: str):
        body = {**VALID_COMPLAINT, "state": "ny"}
        r = await client.post(COMPLAINTS_URL, json=body, headers=_auth(analyst_token))
        # state has min=2 max=2; we send lowercase, route uppercases on insert
        assert r.status_code == 201
        assert r.json()["state"] == "NY"

    async def test_submit_enqueues_for_classification(
        self, client: AsyncClient, analyst_token: str
    ):
        from app.database import AsyncSessionLocal
        from app.models.job import Job, JobKind

        r = await client.post(COMPLAINTS_URL, json=VALID_COMPLAINT, headers=_auth(analyst_token))
        assert r.status_code == 201
        async with AsyncSessionLocal() as session:
            jobs = (await session.exec(select(Job))).all()
        assert len(jobs) == 1
        assert str(jobs[0].complaint_id) == r.json()["id"]
        assert jobs[0].kind == JobKind.classification


# ── get by id ─────────────────────────────────────────────────────────────────


class TestGetById:
    async def test_get_returns_complaint(self, client: AsyncClient, analyst_token: str):
        created = await client.post(
            COMPLAINTS_URL, json=VALID_COMPLAINT, headers=_auth(analyst_token)
        )
        cid = created.json()["id"]

        r = await client.get(f"{COMPLAINTS_URL}{cid}", headers=_auth(analyst_token))
        assert r.status_code == 200
        assert r.json()["id"] == cid

    async def test_unknown_id_returns_404(self, client: AsyncClient, analyst_token: str):
        r = await client.get(
            f"{COMPLAINTS_URL}00000000-0000-0000-0000-000000000000",
            headers=_auth(analyst_token),
        )
        assert r.status_code == 404

    async def test_bad_uuid_returns_422(self, client: AsyncClient, analyst_token: str):
        r = await client.get(f"{COMPLAINTS_URL}not-a-uuid", headers=_auth(analyst_token))
        assert r.status_code == 422


# ── list / pagination / filters ───────────────────────────────────────────────


class TestList:
    async def test_empty_list(self, client: AsyncClient, analyst_token: str):
        r = await client.get(COMPLAINTS_URL, headers=_auth(analyst_token))
        assert r.status_code == 200
        body = r.json()
        assert body == {"items": [], "total": 0, "limit": 50, "offset": 0}

    async def test_list_filters_and_paginates(self, client: AsyncClient, analyst_token: str):
        # Seed 3 complaints across two products
        for prod in ["Mortgage", "Mortgage", "Credit card"]:
            await client.post(
                COMPLAINTS_URL,
                json={**VALID_COMPLAINT, "product": prod},
                headers=_auth(analyst_token),
            )

        # No filter → 3
        r = await client.get(COMPLAINTS_URL, headers=_auth(analyst_token))
        assert r.json()["total"] == 3

        # Filter by product → 2
        r = await client.get(
            COMPLAINTS_URL, params={"product": "Mortgage"}, headers=_auth(analyst_token)
        )
        body = r.json()
        assert body["total"] == 2
        assert len(body["items"]) == 2
        assert all(item["product"] == "Mortgage" for item in body["items"])

        # Pagination — limit=1 returns 1 item but total still 3
        r = await client.get(COMPLAINTS_URL, params={"limit": 1}, headers=_auth(analyst_token))
        body = r.json()
        assert body["total"] == 3
        assert len(body["items"]) == 1
        assert body["limit"] == 1


# ── bulk import ───────────────────────────────────────────────────────────────


class TestBulkImport:
    async def test_requires_admin(self, client: AsyncClient, analyst_token: str):
        r = await client.post(
            BULK_IMPORT_URL,
            json={"path": "/fine_tuning/data/raw/anything.csv"},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 403

    async def test_requires_auth(self, client: AsyncClient):
        r = await client.post(BULK_IMPORT_URL, json={"path": "/fine_tuning/data/raw/anything.csv"})
        assert r.status_code == 401

    async def test_rejects_path_outside_sandbox(self, client: AsyncClient, admin_token: str):
        r = await client.post(
            BULK_IMPORT_URL,
            json={"path": "/etc/passwd"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 400

    async def test_missing_file_returns_404(
        self, client: AsyncClient, admin_token: str, tmp_path: Path, monkeypatch
    ):
        # Allow tmp_path so the sandbox check passes, then point at a non-existent file
        from app.api.routes import complaints as cr

        monkeypatch.setattr(cr, "ALLOWED_IMPORT_ROOTS", (tmp_path,))
        r = await client.post(
            BULK_IMPORT_URL,
            json={"path": str(tmp_path / "missing.csv")},
            headers=_auth(admin_token),
        )
        assert r.status_code == 404

    async def test_successful_import(
        self, client: AsyncClient, admin_token: str, tmp_path: Path, monkeypatch
    ):
        from app.api.routes import complaints as cr

        monkeypatch.setattr(cr, "ALLOWED_IMPORT_ROOTS", (tmp_path,))

        csv_path = tmp_path / "tiny.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "complaint_id",
                    "consumer_complaint_narrative",
                    "product",
                    "sub_product",
                    "issue",
                    "sub_issue",
                    "company",
                    "company_response",
                    "state",
                    "date_received",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "complaint_id": "1001",
                    "consumer_complaint_narrative": "I was charged a late fee even though I paid on time.",
                    "product": "Credit card",
                    "sub_product": "",
                    "issue": "Fee",
                    "sub_issue": "",
                    "company": "BankCo",
                    "company_response": "In progress",
                    "state": "CA",
                    "date_received": "2024-01-15",
                }
            )
            w.writerow(
                {
                    "complaint_id": "1002",
                    "consumer_complaint_narrative": "My mortgage payment was misapplied to the wrong account.",
                    "product": "Mortgage",
                    "sub_product": "",
                    "issue": "Payment",
                    "sub_issue": "",
                    "company": "MortgageCo",
                    "company_response": "Closed",
                    "state": "NY",
                    "date_received": "2024-02-20",
                }
            )
            w.writerow(
                {
                    "complaint_id": "",  # cannot distinguish it from a staff submission on replay
                    "consumer_complaint_narrative": "Funds transfer never reached the recipient.",
                    "product": "Money transfer",
                    "sub_product": "",
                    "issue": "Delay",
                    "sub_issue": "",
                    "company": "TransferCo",
                    "company_response": "In progress",
                    "state": "TX",
                    "date_received": "2024-03-10",
                }
            )

        r = await client.post(
            BULK_IMPORT_URL,
            json={"path": str(csv_path), "batch_size": 100},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["rows_read"] == 3
        assert body["rows_inserted"] == 2
        assert body["duplicates"] == 0
        assert body["rows_skipped"] == body["missing_ids"] == 1
        assert body["missing_narratives"] == body["invalid_rows"] == 0
        assert body["malformed_dates"] == 0
        assert body["batches"] == 1

        # Verify they're actually in the listing
        listed = await client.get(COMPLAINTS_URL, headers=_auth(admin_token))
        assert listed.json()["total"] == 2

    @pytest.mark.parametrize(
        "content",
        [
            b"",
            b"consumer_complaint_narrative\nNo source column\n",
            b"complaint_id,complaint_id,consumer_complaint_narrative\n1,2,Example\n",
            b"complaint_id,consumer_complaint_narrative\n1,\xff\n",
            b'complaint_id,consumer_complaint_narrative\n1,"unfinished\n',
        ],
    )
    async def test_unreadable_format_rejected_without_echoing_data(
        self, client, admin_token, tmp_path, monkeypatch, content
    ):
        from app.api.routes import complaints as cr

        monkeypatch.setattr(cr, "ALLOWED_IMPORT_ROOTS", (tmp_path,))
        path = tmp_path / "internal.csv"
        path.write_bytes(content)
        response = await client.post(
            BULK_IMPORT_URL, json={"path": str(path)}, headers=_auth(admin_token)
        )
        assert response.status_code == 422
        assert "CSV" in response.json()["detail"]
        assert str(path) not in response.text
        assert "unfinished" not in response.text

    async def test_import_is_idempotent(
        self, client: AsyncClient, admin_token: str, tmp_path: Path, monkeypatch
    ):
        from app.api.routes import complaints as cr

        monkeypatch.setattr(cr, "ALLOWED_IMPORT_ROOTS", (tmp_path,))

        csv_path = tmp_path / "dup.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "complaint_id",
                    "consumer_complaint_narrative",
                    "product",
                    "sub_product",
                    "issue",
                    "sub_issue",
                    "company",
                    "company_response",
                    "state",
                    "date_received",
                ],
            )
            w.writeheader()
            w.writerow(
                {
                    "complaint_id": "9001",
                    "consumer_complaint_narrative": "A complaint that we will try to import twice.",
                    "product": "Checking account",
                    "sub_product": "",
                    "issue": "Fees",
                    "sub_issue": "",
                    "company": "BankCo",
                    "company_response": "Closed",
                    "state": "CA",
                    "date_received": "2024-04-01",
                }
            )

        first = await client.post(
            BULK_IMPORT_URL,
            json={"path": str(csv_path), "batch_size": 100},
            headers=_auth(admin_token),
        )
        assert first.json()["rows_inserted"] == 1

        second = await client.post(
            BULK_IMPORT_URL,
            json={"path": str(csv_path), "batch_size": 100},
            headers=_auth(admin_token),
        )
        assert second.status_code == 200
        assert second.json()["rows_read"] == 1
        assert second.json()["rows_inserted"] == 0
        assert second.json()["duplicates"] == 1
        assert second.json()["rows_skipped"] == 0


# ── triage queue ──────────────────────────────────────────────────────────────


def _queued(**overrides):
    """Build an unsaved Complaint with queue-relevant defaults."""
    from app.models.complaint import Complaint, ComplaintStatus

    fields = {
        "narrative": "A narrative comfortably above the minimum length for a complaint.",
        "product": "Credit card",
        "company": "BigBank",
        "status": ComplaintStatus.classified,
        "sentiment": "negative",
        "urgency": 3,
        "priority_score": 0.5,
    }
    fields.update(overrides)
    return Complaint(**fields)


async def _seed_queue(*complaints) -> None:
    from app.database import engine

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        for c in complaints:
            s.add(c)
        await s.commit()


QUEUE_URL = "/api/v1/complaints/queue"


def _work_case(**kwargs):
    return _queued(**{"classification_outcome": ClassificationState.manual, **kwargs})


def _work_job(case, kind=JobKind.resolution, **kwargs):
    return Job(
        complaint_id=case.id,
        kind=kind,
        idempotency_key=f"{case.id}-{kind}",
        case_version=case.case_version,
        input_revision=case.input_revision,
        **kwargs,
    )


class TestStaffQueue:
    async def test_legacy_viewer_contract_does_not_expose_staff_advice(self, client, viewer_token):
        await _seed_queue(_work_case(cfpb_complaint_id="public"))
        base = await client.get(QUEUE_URL, headers=_auth(viewer_token))
        assert base.status_code == 200
        assert set(base.json()) == {"items", "total", "limit", "offset"}
        assert "work_reason" not in base.json()["items"][0]
        for view in ("ready", "blocked", "processing", "completed", "history", "public"):
            denied = await client.get(
                QUEUE_URL, params={"work_view": view}, headers=_auth(viewer_token)
            )
            assert denied.status_code == 403
        assert (await client.get(QUEUE_URL, params={"work_view": "ready"})).status_code == 401

    async def test_filters_apply_before_paging_and_equal_scores_have_stable_order(
        self, client, analyst_token
    ):
        when = datetime(2026, 1, 1)
        cases = [_work_case(company="Bank", created_at=when) for _ in range(3)]
        await _seed_queue(
            *cases,
            _work_case(company="Bank", cfpb_complaint_id="public", priority_score=1),
            _work_case(company="Bank", status=ComplaintStatus.resolved, priority_score=1),
            _work_case(company="Other", priority_score=1),
        )
        found = []
        params = {"work_view": "ready", "limit": 1, "company": "Bank"}
        for offset in range(4):
            response = await client.get(
                QUEUE_URL, params={**params, "offset": offset}, headers=_auth(analyst_token)
            )
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["work_view"] == "ready" and data["total"] == 3
            assert data["counts"] == {
                "ready": 3,
                "blocked": 0,
                "processing": 0,
                "completed": 0,
                "history": 1,
            }
            found.extend(row["id"] for row in data["items"])
        assert found == sorted(str(c.id) for c in cases)
        for view, reason in (("public", "Public report"), ("history", "Legacy outcome unknown")):
            page = await client.get(
                QUEUE_URL, params={**params, "work_view": view}, headers=_auth(analyst_token)
            )
            assert page.json()["total"] == 1
            assert page.json()["items"][0]["work_reason"] == reason
        filtered = await client.get(
            QUEUE_URL, params={**params, "status": "pending"}, headers=_auth(analyst_token)
        )
        assert filtered.json()["total"] == 0 and not filtered.json()["items"]
        invalid = await client.get(
            QUEUE_URL, params={"work_view": "other"}, headers=_auth(analyst_token)
        )
        assert invalid.status_code == 422

    async def test_unattributed_rows_need_inspection_before_triage(self, client, admin_token):
        pending = ComplaintStatus.pending
        await _seed_queue(
            _queued(company="Orphan", status=pending),
            _queued(company="Legacy", classification_outcome=ClassificationState.legacy_unknown),
            _queued(company="Blank", cfpb_complaint_id=" \t ", status=pending),
            _work_case(company="Staff", status=ComplaintStatus.classified),
        )
        blocked = await client.get(
            QUEUE_URL, params={"work_view": "blocked"}, headers=_auth(admin_token)
        )
        data = blocked.json()
        assert data["counts"]["ready"] == 1
        assert {item["company"] for item in data["items"]} == {"Orphan", "Legacy", "Blank"}
        assert {item["work_reason"] for item in data["items"]} == {"Source unconfirmed"}
        public = await client.get(
            QUEUE_URL, params={"work_view": "public"}, headers=_auth(admin_token)
        )
        assert public.json()["total"] == 0

    async def test_only_current_foreground_jobs_determine_work(self, client, admin_token):
        from uuid import uuid4

        failed = _work_case(company="Failed", status=ComplaintStatus.needs_review)
        old = _work_case(company="Old", case_version=3, input_revision=2)
        active = _work_case(company="Active", status=ComplaintStatus.escalated)
        retry = _work_case(
            company="Retry",
            status=ComplaintStatus.pending,
            classification_outcome=ClassificationState.unavailable,
        )
        expired = _work_case(company="Expired", status=ComplaintStatus.agent_triggered)
        index = _work_case(company="Index")
        await _seed_queue(failed, old, active, retry, expired, index)
        old_job = _work_job(old, status=JobStatus.failed)
        old_job.case_version -= 1
        different_inputs = _work_job(old, JobKind.classification)
        different_inputs.input_revision -= 1
        await _seed_queue(
            _work_job(
                failed,
                status=JobStatus.failed,
                last_error_code="internal",
                payload={"feedback": "private"},
            ),
            old_job,
            different_inputs,
            _work_job(active),
            _work_job(retry, JobKind.classification),
            _work_job(index, JobKind.index, status=JobStatus.failed),
            _work_job(
                expired,
                status=JobStatus.running,
                lease_token=uuid4(),
                heartbeat_at=datetime.utcnow() - timedelta(hours=2),
                lease_expires_at=datetime.utcnow() - timedelta(hours=1),
            ),
        )
        for view, expected in (
            ("ready", {"Old", "Index"}),
            ("processing", {"Active", "Retry"}),
            ("blocked", {"Expired", "Failed"}),
        ):
            response = await client.get(
                QUEUE_URL, params={"work_view": view}, headers=_auth(admin_token)
            )
            assert response.status_code == 200, response.text
            rows = response.json()["items"]
            assert {r["company"] for r in rows} == expected
            assert all(r["work_reason"] and r["next_action"] for r in rows)
            assert all(
                word not in response.text
                for word in ("private", "internal", "lease_token", "payload")
            )
            if view == "blocked":
                assert {r["work_reason"] for r in rows} == {
                    "Worker lease expired",
                    "Drafting failed",
                }

    async def test_latest_revision_and_unknown_history_have_separate_paths(
        self, client, analyst_token
    ):
        stale = _work_case(company="Stale", status=ComplaintStatus.draft_ready, input_revision=2)
        good = _work_case(company="Current", status=ComplaintStatus.draft_ready, input_revision=2)
        bad = _work_case(company="Checks", status=ComplaintStatus.needs_review)
        await _seed_queue(
            stale,
            good,
            bad,
            _work_case(company="Orphan", status=ComplaintStatus.agent_triggered),
            _work_case(company="Approval missing", status=ComplaintStatus.response_approved),
            _work_case(company="Legacy", legacy_approval_outcome_unknown=True),
        )
        await _seed_queue(
            Resolution(
                complaint_id=stale.id, draft_text="Stale", guardrail_status=GuardrailStatus.passed
            ),
            Resolution(
                complaint_id=good.id, draft_text="Replaced", guardrail_status=GuardrailStatus.failed
            ),
            Resolution(
                complaint_id=good.id,
                draft_text="Current",
                version=2,
                input_revision=2,
                guardrail_status=GuardrailStatus.passed,
            ),
            Resolution(
                complaint_id=bad.id, draft_text="Failed", guardrail_status=GuardrailStatus.failed
            ),
        )
        ready = await client.get(
            QUEUE_URL, params={"work_view": "ready"}, headers=_auth(analyst_token)
        )
        (current,) = ready.json()["items"]
        assert (
            current["company"] == "Current" and current["next_action"] == "Review the latest text"
        )
        assert ready.json()["counts"]["history"] == 1
        blocked = await client.get(
            QUEUE_URL, params={"work_view": "blocked"}, headers=_auth(analyst_token)
        )
        assert {r["company"]: r["next_action"] for r in blocked.json()["items"]} == {
            "Stale": "Save a new revision",
            "Orphan": "Write a response manually",
            "Checks": "Inspect checks and revise",
            "Approval missing": "Check the recorded decision",
        }


class TestTriageQueue:
    async def test_unavailable_filter_exposes_null_labels_and_retained_provenance(
        self, client: AsyncClient, analyst_token: str
    ):
        from app.models.complaint import ClassificationState, ComplaintStatus

        await _seed_queue(
            _queued(
                company="No labels",
                status=ComplaintStatus.needs_review,
                classification_outcome=ClassificationState.unavailable,
                sentiment=None,
                urgency=None,
                priority_score=None,
                classification_error="providers_unavailable",
            ),
            _queued(
                company="Retained",
                classification_outcome=ClassificationState.unavailable,
                classification_stale=True,
                classification_source="groq",
            ),
            _queued(
                company="Awaiting retry",
                status=ComplaintStatus.pending,
                classification_outcome=ClassificationState.unavailable,
            ),
            _queued(
                company="Unattempted",
                status=ComplaintStatus.pending,
                classification_outcome=ClassificationState.pending,
            ),
            _queued(company="Success", classification_outcome=ClassificationState.succeeded),
            _queued(
                company="Closed",
                status=ComplaintStatus.resolved,
                classification_outcome=ClassificationState.unavailable,
            ),
        )
        r = await client.get(
            QUEUE_URL,
            params={"classification_outcome": "unavailable"},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 200, r.text
        rows = {row["company"]: row for row in r.json()["items"]}
        assert set(rows) == {"No labels", "Retained", "Awaiting retry"}
        assert rows["No labels"]["urgency"] is None
        assert rows["No labels"]["classification_error"] == "providers_unavailable"
        assert rows["Retained"]["classification_source"] == "groq"
        assert rows["Retained"]["classification_stale"] is True

        r = await client.get(QUEUE_URL, headers=_auth(analyst_token))
        assert {row["company"] for row in r.json()["items"]} == {
            "No labels",
            "Retained",
            "Awaiting retry",
            "Success",
        }
        r = await client.get(
            QUEUE_URL, params={"classification_outcome": "pending"}, headers=_auth(analyst_token)
        )
        assert [row["company"] for row in r.json()["items"]] == ["Unattempted"]

    async def test_orders_by_priority_desc_nulls_last(
        self, client: AsyncClient, analyst_token: str
    ):
        await _seed_queue(
            _queued(company="Mid", priority_score=0.5),
            _queued(company="Top", priority_score=0.9),
            _queued(company="Unscored", priority_score=None, urgency=None),
        )

        r = await client.get(QUEUE_URL, headers=_auth(analyst_token))
        assert r.status_code == 200, r.text
        assert [i["company"] for i in r.json()["items"]] == ["Top", "Mid", "Unscored"]

    async def test_excludes_pending_and_resolved_by_default(
        self, client: AsyncClient, analyst_token: str
    ):
        from app.models.complaint import ComplaintStatus

        await _seed_queue(
            _queued(company="Fresh", status=ComplaintStatus.pending),
            _queued(company="Done", status=ComplaintStatus.resolved),
            _queued(company="Active", status=ComplaintStatus.escalated),
        )

        r = await client.get(QUEUE_URL, headers=_auth(analyst_token))
        assert r.status_code == 200
        body = r.json()
        assert [i["company"] for i in body["items"]] == ["Active"]
        assert body["total"] == 1

    async def test_status_filter_overrides_default_scope(
        self, client: AsyncClient, analyst_token: str
    ):
        from app.models.complaint import ComplaintStatus

        await _seed_queue(
            _queued(company="Fresh", status=ComplaintStatus.pending),
            _queued(company="Active", status=ComplaintStatus.classified),
        )

        r = await client.get(QUEUE_URL, params={"status": "pending"}, headers=_auth(analyst_token))
        assert r.status_code == 200
        assert [i["company"] for i in r.json()["items"]] == ["Fresh"]

    async def test_urgency_range_filter(self, client: AsyncClient, analyst_token: str):
        await _seed_queue(
            _queued(company="Low", urgency=1),
            _queued(company="Mid", urgency=3),
            _queued(company="High", urgency=5),
        )

        r = await client.get(
            QUEUE_URL,
            params={"urgency_min": 2, "urgency_max": 4},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 200
        assert [i["company"] for i in r.json()["items"]] == ["Mid"]

    async def test_urgency_min_above_max_rejected(self, client: AsyncClient, analyst_token: str):
        r = await client.get(
            QUEUE_URL,
            params={"urgency_min": 4, "urgency_max": 2},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 422

    async def test_sentiment_filter(self, client: AsyncClient, analyst_token: str):
        await _seed_queue(
            _queued(company="Angry", sentiment="extreme_negative"),
            _queued(company="Calm", sentiment="neutral"),
        )

        r = await client.get(
            QUEUE_URL, params={"sentiment": "extreme_negative"}, headers=_auth(analyst_token)
        )
        assert r.status_code == 200
        assert [i["company"] for i in r.json()["items"]] == ["Angry"]

    async def test_narrative_preview_is_truncated(self, client: AsyncClient, analyst_token: str):
        from app.schemas.complaint import QUEUE_PREVIEW_CHARS

        await _seed_queue(_queued(narrative="x" * 1000))

        r = await client.get(QUEUE_URL, headers=_auth(analyst_token))
        assert r.status_code == 200
        item = r.json()["items"][0]
        assert len(item["narrative_preview"]) == QUEUE_PREVIEW_CHARS
        assert "narrative" not in item

    async def test_requires_auth(self, client: AsyncClient):
        r = await client.get(QUEUE_URL)
        assert r.status_code == 401


# ── similar complaints ────────────────────────────────────────────────────────


def _fake_vector_search(hits, recorder=None):
    """Stand-in for the VectorStore seam: returns canned hits, records args."""
    from app.services.vector_store import SimilarComplaint

    class _FakeStore:
        def search_similar(self, vector, filters, limit):
            if recorder is not None:
                recorder.update({"vector": vector, "filters": filters, "limit": limit})
            return [SimilarComplaint(complaint_id=str(i), score=s, payload={}) for i, s in hits]

    return _FakeStore()


def _patch_similar(monkeypatch, store):
    import app.services.similarity as cr

    monkeypatch.setattr(cr, "embed_text", lambda text: [0.1] * 384)
    monkeypatch.setattr(cr, "get_default_store", lambda: store)


class TestSimilarComplaints:
    async def test_returns_hits_excluding_self(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        query = _queued(company="Query", company_response="Closed with explanation")
        near = _queued(
            company="Near",
            cfpb_complaint_id="1",
            date_received=datetime(2020, 1, 1),
            company_response="Closed with relief",
        )
        far = _queued(
            company="Far",
            cfpb_complaint_id="2",
            date_received=datetime(2020, 1, 2),
            company_response=None,
        )
        await _seed_queue(query, near, far)

        store = _fake_vector_search([(query.id, 0.999), (near.id, 0.91), (far.id, 0.83)])
        _patch_similar(monkeypatch, store)

        r = await client.get(f"{COMPLAINTS_URL}{query.id}/similar", headers=_auth(analyst_token))
        assert r.status_code == 200, r.text
        items = r.json()["items"]
        assert [i["company"] for i in items] == ["Near", "Far"]
        assert items[0]["similarity_score"] == 0.91
        assert items[0]["company_response"] == "Closed with relief"
        assert "narrative" not in items[0]  # lean row, preview only

    async def test_self_exclusion_does_not_shrink_page(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        """A one-result page still has room for a match after excluding self."""
        query = _queued(company="Query")
        near = _queued(company="Near", cfpb_complaint_id="3", date_received=datetime(2020, 1, 1))
        await _seed_queue(query, near)

        recorder = {}
        store = _fake_vector_search([(query.id, 0.999), (near.id, 0.9)], recorder)
        _patch_similar(monkeypatch, store)

        r = await client.get(
            f"{COMPLAINTS_URL}{query.id}/similar",
            params={"limit": 1},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 200
        assert [i["company"] for i in r.json()["items"]] == ["Near"]
        assert recorder["limit"] == 51

    async def test_product_filter_forwarded_to_store(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        query = _queued()
        await _seed_queue(query)

        recorder = {}
        _patch_similar(monkeypatch, _fake_vector_search([], recorder))

        r = await client.get(
            f"{COMPLAINTS_URL}{query.id}/similar",
            params={"product": "Mortgage"},
            headers=_auth(analyst_token),
        )
        assert r.status_code == 200
        assert recorder["filters"] == {"product": "Mortgage"}

    async def test_hits_missing_from_db_are_skipped(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        """A stale vector index must not 500 the endpoint."""
        import uuid as _uuid

        query = _queued(company="Query")
        near = _queued(company="Near", cfpb_complaint_id="3", date_received=datetime(2020, 1, 1))
        await _seed_queue(query, near)

        ghost = _uuid.uuid4()  # embedded once, row since deleted
        store = _fake_vector_search([(near.id, 0.9), (ghost, 0.85)])
        _patch_similar(monkeypatch, store)

        r = await client.get(f"{COMPLAINTS_URL}{query.id}/similar", headers=_auth(analyst_token))
        assert r.status_code == 200
        assert [i["company"] for i in r.json()["items"]] == ["Near"]

    async def test_only_prior_public_reports_with_canonical_product(
        self, client: AsyncClient, viewer_token: str, monkeypatch
    ):
        query = _queued(cfpb_complaint_id="query", date_received=datetime(2024, 1, 5, 15))
        cases = [
            _queued(cfpb_complaint_id="later", date_received=datetime(2024, 1, 6)),
            _queued(cfpb_complaint_id="same", date_received=datetime(2024, 1, 5)),
            _queued(cfpb_complaint_id="undated"),
            _queued(cfpb_complaint_id=" ", date_received=datetime(2024, 1, 4)),
            _queued(cfpb_complaint_id=None, date_received=datetime(2024, 1, 4)),
            _queued(
                cfpb_complaint_id="different", product="Loan", date_received=datetime(2024, 1, 4)
            ),
            _queued(cfpb_complaint_id="eligible", date_received=datetime(2024, 1, 4)),
        ]
        await _seed_queue(query, *cases)
        _patch_similar(monkeypatch, _fake_vector_search([(c.id, 0.88) for c in cases]))
        reply = await client.get(
            f"{COMPLAINTS_URL}{query.id}/similar",
            params={"product": "Credit card", "limit": 1},
            headers=_auth(viewer_token),
        )
        assert reply.status_code == 200
        assert reply.json()["scope"] == "earlier_public"
        assert [item["id"] for item in reply.json()["items"]] == [str(cases[-1].id)]

    async def test_unknown_complaint_returns_404(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        import uuid as _uuid

        _patch_similar(monkeypatch, _fake_vector_search([]))
        r = await client.get(
            f"{COMPLAINTS_URL}{_uuid.uuid4()}/similar", headers=_auth(analyst_token)
        )
        assert r.status_code == 404

    async def test_store_failure_returns_503(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        query = _queued()
        await _seed_queue(query)

        class _DownStore:
            def search_similar(self, vector, filters, limit):
                raise ConnectionError("qdrant unreachable")

        _patch_similar(monkeypatch, _DownStore())

        r = await client.get(f"{COMPLAINTS_URL}{query.id}/similar", headers=_auth(analyst_token))
        assert r.status_code == 503

    async def test_limit_out_of_range_rejected(
        self, client: AsyncClient, analyst_token: str, monkeypatch
    ):
        query = _queued()
        await _seed_queue(query)
        _patch_similar(monkeypatch, _fake_vector_search([]))

        for bad in (0, 11):
            r = await client.get(
                f"{COMPLAINTS_URL}{query.id}/similar",
                params={"limit": bad},
                headers=_auth(analyst_token),
            )
            assert r.status_code == 422

    async def test_requires_auth(self, client: AsyncClient):
        import uuid as _uuid

        r = await client.get(f"{COMPLAINTS_URL}{_uuid.uuid4()}/similar")
        assert r.status_code == 401


# ── writer gate (viewer is read-only) ───────────────────────────────────────────


class TestWriterGate:
    async def test_viewer_cannot_submit(self, client: AsyncClient, viewer_token: str):
        r = await client.post(COMPLAINTS_URL, json=VALID_COMPLAINT, headers=_auth(viewer_token))
        assert r.status_code == 403

    async def test_viewer_can_still_read(self, client: AsyncClient, viewer_token: str):
        # read-only means reads still work — the gate is on writes, not the account
        r = await client.get(COMPLAINTS_URL, headers=_auth(viewer_token))
        assert r.status_code == 200

    async def test_analyst_can_submit(self, client: AsyncClient, analyst_token: str):
        # Explicitly provisioned staff retain write access.
        r = await client.post(COMPLAINTS_URL, json=VALID_COMPLAINT, headers=_auth(analyst_token))
        assert r.status_code == 201


# ── facets (filter dropdown values) ─────────────────────────────────────────────


class TestFacets:
    FACETS_URL = "/api/v1/complaints/facets"

    async def test_distinct_sorted_products_and_companies(
        self, client: AsyncClient, analyst_token: str
    ):
        await _seed_queue(
            _queued(product="Mortgage", company="Acme"),
            _queued(product="Mortgage", company="Beta"),
            _queued(product="Credit card", company="Acme"),
        )
        r = await client.get(self.FACETS_URL, headers=_auth(analyst_token))
        assert r.status_code == 200, r.text
        body = r.json()
        # declared before /{complaint_id}, so "facets" isn't parsed as a UUID (422)
        assert body["products"] == ["Credit card", "Mortgage"]  # distinct + sorted
        assert body["companies"] == ["Acme", "Beta"]

    async def test_requires_auth(self, client: AsyncClient):
        r = await client.get(self.FACETS_URL)
        assert r.status_code == 401
