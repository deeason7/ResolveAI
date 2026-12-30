# Architecture

This describes the implementation and its known limits. The initial review was
2026-10-17; access control, classification outcomes, sessions, PostgreSQL verification
and backup handling were revised on 2026-10-18. Exact review and durable jobs were
added subsequently; deployment and legacy-work reconciliation remain separate steps.

## Runtime topology

| Component | Current role |
|---|---|
| FastAPI | API, authentication, validation and rate limits |
| PostgreSQL | Business records, immutable review events and durable processing jobs |
| Redis | Refresh-token revocation and request limits; legacy streams await cutover |
| Qdrant | 384-dimensional narrative embeddings for similarity search |
| Neo4j with APOC | Company/product/issue relationships and seeded reference material |
| Ollama | Optional local inference when a compatible model is installed |
| Streamlit | Reviewer interface; Python makes API requests on the server |

Development Compose includes these services. Production Compose starts the workers
as services and makes Ollama opt-in. The managed hosting configuration runs the API
and a coordinated worker for all three job kinds in one container under
supervisord, with external datastores.
Both production environment examples set `LLM_SKIP_LOCAL=true`: their default
classification path is cloud inference, not the fine-tuned local model.

## State and queue boundary

PostgreSQL stores business state and processing intent in the same transaction.
Workers poll its jobs table directly. Redis remains part of authentication and
rate limiting, but no longer decides whether classification or drafting work exists.
Qdrant and Neo4j remain derived indexes.

```mermaid
sequenceDiagram
    participant U as Client
    participant API as FastAPI
    participant PG as PostgreSQL
    participant W as Classification worker
    participant L as Configured model provider
    U->>API: Submit complaint
    API->>PG: Commit pending complaint + classification job
    API-->>U: Complaint ID
    W->>PG: Claim job with a renewable lease
    W->>L: Classify outside a database transaction
    W->>PG: Check lease and case/input versions
    W->>PG: Commit labels + telemetry + downstream jobs + completion
```

The claim uses a short `FOR UPDATE SKIP LOCKED` transaction. Expiry permits another
worker to retry; the lease token prevents the previous owner from saving a late
result. Heartbeats renew long calls. Result persistence takes the case lock before
the job lock and validates both identities. A successful classification enqueues
indexing, and high-priority cases also enqueue drafting, in that same transaction.
A failed transaction preserves the original work for retry without partially
saving labels or follow-up jobs.

Accepted work is retained even beyond the admission ceiling. New intake/batches
receive a visible capacity error before state changes; already accepted workflows
can finish their bounded follow-ups. Exhausted jobs remain inspectable and staff
can explicitly retry eligible intents. Model calls may repeat after a crash or
expired lease; this is not exactly-once external execution. Failed/stale attempt
cost accounting is not yet a complete provider-call ledger.

Synchronous model calls are offloaded with `asyncio.to_thread`. Workers end their
read transaction before external work. Classification-triggered drafts remain
`escalated` while running; explicit requests mark `agent_triggered` when scheduled.
Claims and failed attempts preserve input/job identity. See [durable jobs](jobs.md)
for retry semantics and the required legacy-queue cutover, and
[review concurrency](review_concurrency.md) for exact review invariants.

## Classification and drafting

The classifier uses an installed local model unless local inference is skipped;
otherwise the configured cloud provider is used. When every provider fails, the
classifier returns no labels. The worker persists an independent classification
outcome (`pending`, `succeeded`, `unavailable`, `manual`, or `legacy_unknown`) plus
source, staleness, attempt time, elapsed latency, and safe error category. Existing
rows receive unknown provenance during migration; their labels remain unchanged.

A new unavailable case has null urgency and priority and moves to `needs_review`
after retries are exhausted. Failed
reclassification retains prior labels/source, marks them stale and preserves its
existing lifecycle. Neither path starts drafting or updates derived indexes.
Generation and regeneration reject unavailable/stale inputs. Successful fallback
records the actual provider and fallback flag. Task latency includes all attempts.

The classification worker skips terminal/manual-source cases. Both workers reject
stale case and input versions before inference and when persisting results. Job
leases also fence expired worker results. Staff can use **Needs triage** to find
unavailable cases and save labels for a specific case version. The API commits
the labels, new input revision and attributed reason together.
[Classification outcomes and rollout](classification.md)

The resolution agent gathers context, drafts a response and retries failed
checks within a fixed limit. If a tool fails, the recorded drafting steps identify
the missing input. A failed retry or later outage keeps the last checked text
with its evidence. New drafts and regeneration prompts use the redacted copy
when a configured pattern matches. Input text can still reach a configured
provider. Use only public or synthetic data.

## Earlier public reports

The detail page and drafting tool use the same ranking and eligibility rules.
Qdrant supplies up to 51 ranked IDs. PostgreSQL supplies the excerpt and checks
the source ID, receipt day, product filter and any issue filter. The drafting
tool uses the current product and issue when known. Same-day, future, private,
missing and self matches are excluded. The cutoff is the earlier UTC calendar
day of receipt or creation. A staff case without a receipt date uses creation,
while an undated public import has no safe cutoff.

A stored input revision must match. A legacy point without a revision can
rank an unedited row at revision 1, with the original embedding unverified.
The model sees the date and excerpt as untrusted background. A company
response category cannot establish what happened to the consumer.

The provisional cosine floor is 0.65. The bounded page can miss eligible
results. A small [offline comparison](testing.md#synthetic-retrieval-check)
documents the trade-off and its limits. Recheck it for a different encoder
or corpus. The graph exposes descriptive totals and keyword links. A seeded
snapshot and a live index have different coverage. Existing aggregate errors
need a rebuild from PostgreSQL.

## Checks and human review

| Check | What it checks | What it does not establish |
|---|---|---|
| Structure | Length and acknowledgment/next-step keywords | A correct or useful response |
| Content patterns | Selected prohibited wording and numeric PII patterns in output | Complete PII removal or protection of cloud-bound inputs |
| Source match | Exact retrieved ID, edition, label and excerpt plus a visible dated label | Currency, claim support, jurisdiction or applicability |
| Tone judge | Model scores for empathy, professionalism and actionability | Factual or legal accuracy |

A validator is mandatory. The tone judge skips drafts with deterministic
failures. A judge outage records an unavailable result. Without a declared
citation the match is skipped, unless a recognizable undeclared marker
causes a failure. The marker list cannot identify every legal assertion.

Only two historical references are available to the drafting tool. Graph IDs
and an exact product category select an offline excerpt. Graph prose and
the model cannot supply a source URL. The [credit reporting example](https://www.govinfo.gov/content/pkg/USCODE-2023-title15/html/USCODE-2023-title15-chap41-subchapIII-sec1681i.htm)
and [credit card billing example](https://www.govinfo.gov/content/pkg/USCODE-2023-title15/html/USCODE-2023-title15-chap41-subchapI-partD-sec1666.htm)
use the 2023 U.S. Code edition. The recorded check date refers to the excerpt.
The effective date is unverified. Read the full provision, exceptions and
current authority before relying on any claim. Other products can proceed
without citations. A manual draft requires human review even if it starts
from a checked response.

Approval requires the exact saved draft ID and displayed case version. A short
case lock serializes decisions, while an immutable review event binds the reviewer
to the text hash. Staff edits create immutable revisions with an author and reason.
Staff can approve these drafts with explicit confirmation that automated checks
were skipped. Export verifies the approval hash and records the exported revision.
New approvals use `response_approved`. Simulated delivery and closure store their
own timestamps and audited reasons, and closure requires an explicit outcome.
Legacy `resolved` rows retain unknown-outcome markers.
[Saved response workflow](review_concurrency.md#reviewer-behavior) · [Product scope](product_scope.md)

## Authentication and API conventions

JWT access tokens travel in the Authorization header. Refresh tokens use an
httpOnly cookie in Streamlit's per-session HTTP client; the browser does not call
the API directly. Database role checks, not hidden controls, must authorize writes.
Public registration is disabled by default outside development/test; when enabled
it creates viewers. The configured demo identity is rejected if it is privileged.
Staff provisioning is an explicit administrative operation; see [access](access.md).
Refresh tokens carry random session IDs and a credential fingerprint. One atomic
Redis SET NX consumes each token until its original expiry. Password changes
invalidate existing refresh credentials; issued access tokens remain valid until
expiry unless the account is disabled. Legacy refresh tokens require a new login.
Production Compose routes Streamlit requests through Caddy's private HTTPS listener
so Secure cookies work with verified TLS; no public API route is added.

Bcrypt inputs are bounded at 72 UTF-8 bytes for hashing and verification. Async
handlers offload bcrypt work and enforce an account ceiling in addition to the
endpoint ceiling. Redis uncertainty fails authentication closed. The existing
aggregate limiter still uses synchronous Redis I/O with bounded socket timeouts;
this remains a performance limit during a slow Redis response.

The staff queue computes [work views](api_reference.md#staff-queue-views) in SQL.
It checks the latest draft, recorded decision and current classification and
resolution jobs. The same statement returns counts and a page of previews,
including counts for an empty page. The queue checks lease expiration
against the database clock. A missing ID alone cannot establish that an
older row came from staff. [New public imports](api_reference.md#public-report-import)
require an ID. The public view uses a separate query that
skips job and review joins. Only the detail page displays the full narrative.

The dashboard and analytics page share cached summaries. A company scorecard
uses one PostgreSQL aggregate request. Some model observability endpoints
still load unbounded rows into Python. Measure those queries before making
scale claims. Displayed cache limits bound how long the client can reuse a
successful response. They say nothing about when a graph or vector index was rebuilt.

## Telemetry and verification

Workers persist model/provider/token/latency/cost fields with some business writes.
This is not a complete provider-call ledger: failed attempts, historical labels,
unknown pricing and historical zero-duration fallback records limit interpretation.
New classification outages use `classify_unavailable`, elapsed task latency and
null usage/cost, so they do not count as successful classifications in drift
sampling. Some aggregate cost endpoints still coalesce unknown cost to zero. Recorded
cost is an estimate for logged calls, not the cost of the corpus or total operation.

## Recovery and database checks

Complete version 2 exports include all application tables in one PostgreSQL
read-only snapshot. Restore requires a matching migrated schema and empty target,
verifies files and relationships, and commits all rows together. See
[backup recovery](backup_recovery.md). Legacy partial exports remain incomplete.

The current [test foundation](testing.md) adds PostgreSQL migration, constraint,
transaction-visibility, concurrency and default-restore checks. Client contract
tests cover demo access behavior. Streamlit AppTest exercises rendering with
synthetic inputs. A separate browser check is needed for the deployed UI.
