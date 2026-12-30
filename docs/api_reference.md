# API reference

Summary of every endpoint. Interactive schemas live at
`http://localhost:8010/api/docs` (OpenAPI) — this page is the map, that page is
the territory. All routes are prefixed `/api/v1`.

**Auth model:** register/login return a short-lived bearer access token and
set a rotating httpOnly refresh cookie. Account routes use
`Authorization: Bearer <access-token>`. Registration, login, refresh and
liveness are public. Readiness uses its own bearer token.
Reads require an account because the corpus contains consumer narratives;
bulk import additionally requires the `admin` role.

## Auth — `/auth`

| Method | Path | Returns | Notes |
|---|---|---|---|
| POST | `/register` | 201 + access token | Sets refresh cookie |
| POST | `/login` | 200 + access token | Sets refresh cookie |
| POST | `/refresh` | 200 + new access token | Rotates the refresh cookie |
| POST | `/logout` | 204 | Revokes the refresh token (Redis blocklist) |
| GET | `/me` | 200 user profile | |

## Complaints — `/complaints`

| Method | Path | Returns | Notes |
|---|---|---|---|
| GET | `/` | Paginated list | Filters: `status`, `product`, `company`, `state`; `limit`/`offset` |
| GET | `/queue` | Priority-sorted triage page | General queue by default, optional staff `work_view`, urgency range and 200-character previews |
| GET | `/{id}` | Full complaint | 404 unknown id |
| GET | `/{id}/similar` | Earlier public reports | Bounded vector ranking with canonical PostgreSQL excerpts, optional `product` filter; `limit` 1–10; **503 if the similarity subsystem is down** (page degrades, complaint still loads) |
| PATCH | `/{id}/classification` | 200 + updated complaint | **Staff.** Send `expected_case_version`, `sentiment`, `intent`, `urgency` (1–5) and `reason` (1–500 characters). A stale case, approved response, or current draft awaiting review returns 409. |
| POST | `/` | 201 + complaint | Commits complaint + classification job atomically; optional `Idempotency-Key` |
| POST | `/bulk-import` | Import counts | **Admin.** [Normalized CSV](#public-report-import) in the mounted data directories |

### Staff queue views

A request without `work_view` retains the general queue for older clients
and viewers. It can include public imports, in-progress cases and cases
awaiting help. An explicit `status` replaces its default status selection.

Analysts and administrators can request
`GET /api/v1/complaints/queue?work_view=ready&limit=25`. The server echoes
`work_view`, supplies `work_reason` and `next_action` on each row, and returns
`counts` for the matching staff views. The public view counts imports separately.
`total` is the selected view's size before paging. A viewer requesting staff
guidance receives 403. An unrecognized view returns 422.

| View | Scope |
|---|---|
| `ready` | Triage, prepare or review a response, simulate delivery or record an outcome |
| `blocked` | Failed or expired work, unavailable classification, rejected or outdated drafts and records needing inspection |
| `processing` | A queued or running classification or drafting job for the current case and input versions |
| `completed` | Cases closed with a recorded outcome, including an explicit unknown outcome |
| `history` | Earlier approvals without verified outcomes |
| `public` | Historical records with a CFPB import ID, regardless of priority |

A nonblank CFPB ID identifies an import. Older files could create rows
without one. The queue marks an unclassified record **Source unconfirmed**
when its classification is pending or unknown and it has no current
classification or drafting job and no draft. Check the source before
working on it. No historical ID or assignment is inferred.

Derived indexing jobs and attempts for older versions have no effect on
these groups. Staff filters apply before counts, ordering and pagination.
Priority and urgency descend with nulls last, then creation time and ID
ascend. Counts and rows come from a single statement. Another request can
observe later changes. A queue suggestion never authorizes a write. Open
the case to check the current text, inputs and permitted actions.

### Public report import

The admin endpoint reads a normalized UTF-8 CSV with unique column names.
It requires `complaint_id` and `consumer_complaint_narrative`. A trimmed
ID identifies one report. The first successfully inserted row wins.
Repeating an ID never replaces the saved fields or creates a staff case.

- `rows_read = rows_inserted + duplicates + rows_skipped`.
- `rows_skipped = missing_ids + missing_narratives + invalid_rows`. Incorrect
  field counts and NUL bytes count as invalid. For well-formed rows the
  importer checks for a blank ID first, then a blank narrative, then fields
  longer than their storage limits.
- `malformed_dates` counts nonempty, unparseable dates on insert attempts,
  including duplicates. It overlaps the counts above. Blank and invalid
  dates stay unknown. An ISO timestamp with an offset converts to UTC.
- `batches` counts committed groups of accepted rows. The default API batch
  size is 10,000. Smaller SQL statements within the group share a transaction.
  Bad headers or unreadable CSV return 422. Earlier committed batches survive.
  Correct the input and replay it with the same IDs.

### Classification and retrieval

Manual classification advances the case and input versions and records the actor
and reason. It can run during a provider outage. The `classification_outcome`
queue filter can show unavailable cases while they are still awaiting retry.
[Classification outcomes](classification.md)

The similarity response has `scope: "earlier_public"` and an `items` array.
An empty list is valid, including for an undated import. The API excludes
the current case, same-day and later reports, invalid public IDs and
mismatched revisions. The [selection rules](architecture.md#earlier-public-reports)
also explain why fewer than the requested number can be returned.

## Resolutions — `/resolutions`

| Method | Path | Returns | Notes |
|---|---|---|---|
| POST | `/{complaint_id}/generate` | **202** job identity/status | Optional `Idempotency-Key`; 409 if already queued/running, response approved or no current classification |
| GET | `/{complaint_id}` | Latest draft | Draft text, nullable per-layer checks and source snapshots, violations, drafting steps and version |
| GET | `/{complaint_id}/revisions` | All versions | |
| POST | `/{complaint_id}/manual` | 201 saved revision | **Staff.** Send `expected_case_version`, `base_resolution_id`, `draft_text` and `reason` |
| POST | `/{complaint_id}/approve` | 200 outcome | **Staff.** Send `resolution_id` and `expected_case_version`. A staff-authored revision requires `confirm_manual_review: true`. |
| POST | `/{complaint_id}/reject` | **202** job identity/status | **Staff.** For automated drafts, send `resolution_id`, `expected_case_version` and `feedback` (10–2000 characters). |
| POST | `/{complaint_id}/export` | 200 UTF-8 text attachment | **Staff.** Send the approved `resolution_id` and current `expected_case_version`. |
| POST | `/{complaint_id}/simulate-delivery` | 200 updated complaint | **Staff.** Send the approved `resolution_id`, current `expected_case_version` and `reason` (1–500 characters). |
| POST | `/{complaint_id}/close-case` | 200 updated complaint | **Staff.** Send the same identity and reason plus an `outcome` of `remediated`, `no_remediation` or `unknown`. |

The latest-draft and revision responses include `case_version`, `input_revision`,
`legacy_provenance`, `author_id`, `author_reason` and `review_action`. Send the exact displayed draft's `id`
and `case_version` as `resolution_id` and `expected_case_version`. A stale case,
older draft or cross-case ID returns an actionable 409. Repeating an exact
rejection returns its original job; a different decision on reviewed text conflicts. Missing identity returns 422; there is no implicit latest-draft approval.
Reload and read the saved response before submitting another decision.

When saving a staff-authored draft, send `base_resolution_id: null` for the first
revision or the latest saved draft ID for an edit. The body accepts up to 20,000
characters of response text and a reason of up to 500 characters. The API stores
the response text verbatim. Staff-authored drafts carry `guardrail_status: pending`
because automated checks were skipped. Automated drafts still require passed
guardrails. To revise a staff-authored draft, save a new revision.

The export endpoint verifies the approval's draft ID and text hash, records the
actor and revision in the audit log, and returns `text/plain; charset=utf-8`.
Unapproved, stale and legacy drafts without an approval event return 409. Each
successful export preparation records an event. Case status stays `response_approved`.

Simulated delivery and closure each advance the case version and record the actor,
reason, approved draft identity and action time. The simulation sends no message.
Closure requires recorded simulated delivery. The complaint exposes
`response_delivered_at`, `closed_at`, and `outcome`. The default triage queue
includes approved, open cases so staff can complete them. Pass an explicit status
filter to inspect prior approved cases, including closed cases.

Approval changes the case to `response_approved`: the exact saved response was
approved. Delivery simulation and closure are separate actions. Legacy `resolved`
rows retain that status with `legacy_approval_outcome_unknown=true`. Every new decision records an immutable review
event with the reviewer, draft ID, versions, decision and text hash.

Generation and rejection commit the case transition, review evidence (for
rejection), and job together. Capacity rejection returns 503 without accepting
changes. Intake and generation accept an `Idempotency-Key` of 1–128 characters,
scoped to the actor and route. Repeating the same content returns its original
case/job; changing content under that key returns 409. Rejection additionally
uses the exact reviewer/draft/case-version identity when no key is supplied.
A replay returns the original job's current status without repeating the review.
See [durable jobs](jobs.md) and [review concurrency](review_concurrency.md).

## Workspace — `/workspace`

| Method | Path | Returns | Notes |
|---|---|---|---|
| GET | `/board` | Case counts and job health | Authenticated; per-kind queued/running/failed counts and oldest pending age |
| POST | `/enqueue/classification` | Enqueued count and kind | **Staff.** `limit` 1–500; skips existing intents |
| POST | `/enqueue/resolution` | Enqueued count and kind | **Staff.** `limit` 1–500; current classified escalations only |

Batches commit all selected transitions and jobs together. Capacity rejection
returns 503 without partial acceptance. A new batch request can select another
batch of eligible cases.

## Jobs — `/jobs`

All job inspection and retry endpoints require an analyst or admin role.
Responses omit payloads, request keys and lease credentials.

| Method | Path | Returns | Notes |
|---|---|---|---|
| GET | `/` | Paginated jobs | `status` defaults to `failed`; optional `kind`; `limit` 1–100 and `offset` |
| GET | `/{job_id}` | Job state and safe failure category | Includes attempts, retry generation and progress timestamps; 404 unknown job |
| POST | `/{job_id}/retry` | Current job | Body: displayed `expected_attempts`, `expected_retry_generation`; stale/ineligible retry returns 409 |

Retry grants the same failed intent another bounded attempt budget. Repeating
that exact retry request returns the accepted generation without multiplying work.

## Analytics — `/analytics`

| Method | Path | Returns |
|---|---|---|
| GET | `/sentiment/trends?days=N` | Daily (day, sentiment, count) buckets; `unclassified` is an explicit bucket |
| GET | `/products/breakdown` | Per-product totals + urgency histogram counts |
| GET | `/companies/risk?limit=N` | Top-N by volume with severity columns (avg urgency, urgent count, extreme count) |

## Knowledge graph — `/graph`

| Method | Path | Returns | Notes |
|---|---|---|---|
| GET | `/company/{name}` | Company profile | Complaint totals and product mix. Deprecated risk and violation fields return null and an empty list. Unknown company returns 404. |
| GET | `/product/{name}/regulations` | Candidate reference links | Optional `issue` narrowing; empty list is a valid 200 |
| GET | `/explore?node_id=&depth=` | Bounded subgraph `{nodes, edges}` | Matches name or id; `depth` capped at 3 (dense graph — fan-out is real) |

The explorer uses node IDs for recentering. Reference and keyword matches
are labeled `REFERENCE_LINK` and `KEYWORD_MATCH`. `REPORTED_RESPONSE`
represents a response category. The graph provides no enforcement findings.

## LLMOps — `/llmops`

| Method | Path | Returns |
|---|---|---|
| GET | `/costs?days=N` | Daily calls/tokens/spend per provider + totals |
| GET | `/latency?days=N` | p50/p95/avg/max per operation |
| GET | `/routing?days=N` | Calls per (provider, fallback-flag) — `none` = deterministic fail-closed |
| GET | `/drift?days=N` | Classifier output mix by classify-call date |
| GET | `/guardrails?layer=&limit=` | Flattened violation log, newest first; `total_violations` counts beyond the page |

## Health

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Process liveness as `{"status":"ok"}` (used by the container healthcheck) |
| GET | `/ready` | `200` ready or `503` with the running revision and the PostgreSQL, schema and Redis results |

`/health` sends `Cache-Control: no-store` and an opaque `X-ResolveAI-Process`
header. The identifier stays stable for the lifetime of the API process and
helps correlate cold starts and restarts.

Configure `READINESS_TOKEN` as a backend secret and pass it as
`Authorization: Bearer <token>` on `/ready`. The route returns `404` when
disabled and `401` for a missing or invalid token when enabled. The readiness
response includes the packaged build revision and checks PostgreSQL connectivity,
the recorded Alembic revisions against the packaged heads, and native Redis
`PING`. Source checkouts can set `BUILD_REVISION` when no packaged marker is
available. The body exposes only the revision and statuses. Verify the expected
revision, worker progress and downstream application behavior during release
smoke tests.

## Conventions worth knowing

- **List endpoints paginate** with `limit`/`offset` and return `total`.
  Similarity search returns `scope` and `items` without pagination.
- **409 means "the API is being honest"**: generate/approve conflicts state
  their reason (case changed, response approved, no current classification) rather
  than failing generically.
- **202 means async**: generate/reject queue work for the resolution
  worker — poll the resolution endpoints or watch the dashboard.
- Validation errors are FastAPI-standard 422s with field-level detail.
- **Rate limits**: 200/min for account and business routes, tightened to 20/min on `/auth/login` and
  `/auth/register` (each attempt costs a bcrypt verify) and 10/min on the
  workspace enqueue routes. Over the line is a 429.
- **Login is deliberately uninformative**: an unknown address and a wrong
  password return the same 401, and take the same time to do it.
