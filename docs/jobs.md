# Durable processing jobs

Complaint intake, generation, rejection and workspace batches commit their case
changes and job intent in one PostgreSQL transaction. Classification completion
commits labels, telemetry, indexing/drafting jobs and its own completion together.
Workers poll PostgreSQL directly; Redis remains necessary for authentication and
production request limits. A Redis outage does not erase committed processing work.

## Ownership and retries

Each job records its kind, case/input revision, request/review identity, attempt
budget, scheduled retry, heartbeat and lease. A short claim transaction selects an
available job with `FOR UPDATE SKIP LOCKED`, increments its attempts and assigns a
random lease token. The default lease is 120 seconds, renewed every 30 seconds.
Database time decides whether a lease is still live. External work holds no case
lock or database transaction.

Saving a result locks the case before the job and checks the live lease plus case
and input versions. An expired or replaced worker cannot save a draft, telemetry
or completion. A crash after commit needs no separate acknowledgement; a crash
before commit permits expiry/retry. The external provider may still receive the
call more than once. Late/discarded attempts are not yet a complete cost ledger.

Default automatic attempts are bounded at three, including reclaimed attempts.
Retryable failures back off from five seconds up to 300 seconds. Provider outages
remain visible as unavailable classification or failed drafting; they do not
produce fallback labels or successful-looking responses. Exhaustion leaves a
retained `failed` job. Invalid input and unexpected programming failures require
inspection instead of unlimited automatic retries. A saved draft with failed
checks is a completed job awaiting human review, rather than a transport retry.

Staff can inspect `GET /api/v1/jobs/` (failed by default, bounded at 100 per page)
and `GET /api/v1/jobs/{id}`. Responses expose safe error categories and attempt
counts, without request payloads or lease tokens. `POST /api/v1/jobs/{id}/retry`
requires the displayed `expected_attempts` and `expected_retry_generation`.
It reuses the same intent, grants another bounded budget and preserves lifetime
attempts. Replaying that exact retry returns the existing generation. Changed
inputs, newer review or an inconsistent retry identity returns 409. Workspace
shows pending/running/failed counts and the age of the oldest unfinished job.

## Admission and request identity

`JOB_MAX_PENDING` defaults to 10,000 queued/running jobs. PostgreSQL serializes
external admission before taking case locks. Requests exceeding capacity receive
503 before changes are accepted. This is an admission threshold, not a retention
limit: existing jobs are never trimmed, and accepted workflows may add bounded
follow-up jobs beyond it. Batches accept 1–500 cases and skip existing intents.

Intake and generation accept a bounded `Idempotency-Key` header. Keys are scoped
to actor and route; the same content returns its original case/job, including
when capacity is full. Different content with the same key returns 409. Without
an intake key, separate submissions create separate cases. A rejection defaults
to its exact draft/version identity, so repeating the same decision and feedback
returns the original job without reopening an approval or generating another
review event. A new batch request may admit another batch of eligible cases.

## Derived indexes

Classification schedules an independent index job. Qdrant upserts by complaint
ID. In the default incremental mode, Neo4j uses unique contribution receipts so replaying the same association
does not repeatedly increment counters. Partial store failure retries indexing
without rerunning inference. Job payloads retain extracted entities for replay.

The backfill and worker use the same Qdrant fields. Both take entities from
the latest index job for the complaint's current input revision. Missing
metadata yields an empty list. Only imports with a CFPB ID include a narrative
preview. Embeddings, entities and other metadata can still contain sensitive
information. Pause case changes and workers for a backfill, then compare
sampled payloads and input revisions to PostgreSQL before resuming writes.
Old points remain unchanged until rewritten.

The worker checks the input revision. If an old external write finishes after a
newer input, it requests a durable rebuild of the current snapshot, including
when the old lease has expired. Same-input writes are equivalent; case review
status is not copied into the vector payload. External stores cannot participate
in the PostgreSQL transaction. A process dying during an external write still
requires reconciliation. Legacy aggregate baselines and taxonomy corrections
need a canonical rebuild; receipts do not repair historical over-counts. Neither
derived store is authoritative for review or case state.

### Building a replacement vector collection

The API, agent and workers read `QDRANT_COLLECTION` on process startup.
The default is `complaint_embeddings`. The ordinary backfill writes to the
configured collection and leaves unrelated points in place. Use a separate
collection for a clean rebuild and retain the previous one for rollback.

1. Check available disk, memory and quota for both collections, including
   temporary segments during indexing. Verify a recoverable PostgreSQL backup,
   the approved model revision, the destination cluster and the data allowed
   there. Embeddings and entities can contain sensitive information even when
   no preview is stored.
2. Stop imports and case changes. Drain active index work and pause writers,
   including any managed worker. Keep the current serving name in the build
   environment. From `backend/`, with the intended database and cluster
   configured, choose an unused name and run a full build.

   ```sh
   .venv/bin/python ../scripts/populate_vector_db.py --new-collection complaint_embeddings_v2
   ```

3. The command rejects the current and original names, an occupied target and
   `--limit`. It creates a product keyword index for filtered search, checks
   IDs and payloads after each batch and requires a nonzero exact point count
   equal to the number of nonblank narratives. Source writes must stay paused
   because a change after verification can make a point stale.
4. Confirm successful completion and a healthy optimizer. Test product-filtered
   and unfiltered queries using fresh embeddings. Check input revisions, query
   case exclusion on the similarity route, public previews and staff privacy.
   Verify a fixed dated public case with a known earlier eligible neighbor.
   Check that a case with no eligible match can return an empty list. A monitor
   that requires a nonempty list needs a known positive fixture before rollout.
   A failed build can leave a partially filled target. Keep it out of service,
   investigate the error and use a fresh name for the retry. The command
   never changes routing or deletes collections.
5. To switch, set `QDRANT_COLLECTION` to the verified name on every API and
   worker process and restart them. Check similarity results and worker
   routing before resuming writes. A versioned target must exist, be populated
   and support the expected vector configuration. The startup checks cannot
   establish that a build finished. Retain its validation evidence.

For rollback, pause writes, restore the previous collection name everywhere,
restart the affected processes and recheck the same searches. Reconcile
changes made since the switch against current PostgreSQL input revisions.
Retire the unused collection only after the rollback window closes.

### Historical graph snapshots

For a historical dashboard, set `GRAPH_MODE=snapshot` on the seeder, API
and every worker. Index jobs continue updating Qdrant and leave Neo4j alone.
The graph combines curated rules with complaints having a nonblank CFPB ID.
Company profiles show the UTC extraction start. Staff intake stays out of
these counts. Changes to imports appear only after a manual refresh.

Use a dedicated empty Neo4j database for the first seed. Keep the old database
available for rollback. Stop other graph writers and verify the target database,
source import totals and available transaction capacity before either operation.
Run from `backend/` with the intended environment loaded.

```sh
# Initial load only
.venv/bin/python ../graph_seed/seed_graph.py --limit 500
```

Compare sample company and product totals with PostgreSQL and verify the
profile timestamp. The limit selects companies by volume with name as the
tie breaker. Product and issue counts cover the entire selected corpus.

For a later refresh of that dedicated snapshot, use
`.venv/bin/python ../graph_seed/seed_graph.py --limit 500 --replace-snapshot`.
The seeder checks the snapshot marker and generation before deleting and
rebuilding graph data in one transaction. A failed write rolls back the data.
Schema constraints are created separately. Never use `--reset` in snapshot
mode. If checks fail, stop and inspect the database. To return to incremental
operation, switch all processes back to the prior database and mode together
and reconcile any missed writes.

## Running and migration boundary

The application supports only `JOB_BACKEND=postgres`; there is no automatic Redis
fallback. Fresh environments apply all migrations through the current Alembic head, then run:

```sh
python -m app.workers.classification_worker
python -m app.workers.resolution_worker
python -m app.workers.index_worker
```

Production Compose runs each as its own process. The Space uses the coordinated
[managed worker](#managed-space-worker).
The bounded operator CLI uses the same transactional batch function:

```sh
python -m app.services.job_cli classify 50
python -m app.services.job_cli resolve 20
python -m app.services.job_cli monitor
python -m app.services.job_cli wait classify 30
```

It uses the operator's configured database; processing can invoke the configured
providers. `scripts/run_live_batch.sh` delegates to this CLI. These commands are
operational actions, not startup checks or offline tests.

**Existing deployments require a reviewed cutover.** The schema migration creates
an empty jobs table. Rehearse the sequence on a disposable copy before scheduling
a change to the deployment.

1. Pause every legacy producer, consumer and case writer. Keep PostgreSQL workers
   paused through reconciliation. Capture the legacy streams and their consumer
   group state, and prepare a database backup for the current schema with a
   verified restore. [Backup and recovery](backup_recovery.md)
2. Apply the durable jobs migration. Inventory unread and pending work from both
   streams and scan database cases. Save the pages, review each plan and apply the
   approved plans. Record a disposition for every source row, including work that
   needs an operator decision.
3. Start the PostgreSQL workers and producers. Verify a synthetic case and inspect
   workspace job counts and oldest pending age. Check processing after a worker
   restart. Retain the legacy snapshot and reconciliation reports until the
   cutover is verified. Redis still serves authentication and request limits.

Run only one queue implementation against the cases. After durable jobs exist,
recover with a compatible release or a forward fix. Complete backups include jobs,
payloads, versions and lease state. Restore into a matching empty schema with
workers stopped, then let matching workers reclaim expired leases. Rebuild and
check derived graph and vector indexes separately from work reconciliation.
[Backup and recovery](backup_recovery.md)

### Managed Space worker

The Space image sets `JOB_WAKE_FILE` to a file in a private writable directory
shared by its API and worker processes. A committed enqueue or operator retry
signals the worker through that file. The worker consumes the signal before it
queries PostgreSQL and drains bounded batches across classification, resolution
and indexing. PostgreSQL owns all job state and leases. Repeated signals can
coalesce because the worker claims durable work from the database.

The worker also drains on startup, when it has a due retry or lease expiration,
and at `JOB_CATCHUP_SECONDS` intervals (one hour by default). Catch-up recovers
work when a wake is lost or an external producer writes to the database. Keep
the API and hosted worker on the same writable filesystem when relying on fast
local wakes. A failed drain retries within 30 seconds, while an empty queue
continues to use the longer catch-up interval. A change to remote connectivity
or worker topology calls for a new hosted test of enqueue latency and recovery.

With the wake file configured, API requests and job phases release their
PostgreSQL connections at the end of each session. Verify from the provider
meter that idle compute suspends between drains, and check resource use and
queue latency with representative traffic before release. The existing Compose
workers continue polling at `JOB_POLL_SECONDS`.

### Inventory legacy work

The inventory CLI is read-only. Run it from `backend/` with the application
settings pointing to the intended Redis or PostgreSQL target. The case inventory
expects the durable jobs schema. Pause legacy producers, consumers and case
writes before collecting pages for a cutover review. Keep reports private
because they contain internal case and stream identifiers.

```sh
umask 077
python -m app.services.legacy_queue_inventory stream classification unread > classification-unread-001.json
python -m app.services.legacy_queue_inventory stream classification pending > classification-pending-001.json
python -m app.services.legacy_queue_inventory stream resolution unread > resolution-unread-001.json
python -m app.services.legacy_queue_inventory stream resolution pending > resolution-pending-001.json
python -m app.services.legacy_queue_inventory cases > cases-001.json
```

Start each scan without `--after`. Each JSON page contains `entries` or `cases`
and a `next_after` cursor. Pass the returned cursor to the same command with
`--after` until `next_after` is `null`. Stream cursors are Redis entry IDs,
such as `1234-0`. Case cursors are complaint UUIDs. The default page size is
100 records and the maximum is 500.

The stream commands use `classification:queue` with consumer group
`classifiers`, and `resolution:queue` with consumer group `resolvers`.
`CLASSIFICATION_QUEUE` and `RESOLUTION_QUEUE` override the stream names.
If the group is absent, the report marks it as missing and the unread scan
returns retained stream entries. Pending pages preserve IDs for trimmed
entries when Redis still exposes them. The report marks missing, invalid or
unversioned payloads and includes complaint IDs and versions where available.
Reviewer feedback is represented by a presence flag.

The case scan returns metadata for `pending`, `escalated` and `agent_triggered`
cases. It includes any expected durable job matching the current case and
input revisions, regardless of the job's state. Inventory pages contain
observations for reconciliation. Keep the separate stream snapshot for recovery.

### Plan and apply reconciliation

Build one read-only plan per inventory page with the database settings pointing
to the migrated target. The plan contains the source page, a database target
fingerprint, an individual disposition for each entry and totals by disposition.

```sh
python -m app.services.legacy_queue_cutover plan classification-unread-001.json > classification-unread-001.plan.json
```

Confirm the target independently. Review each entry and the totals. `enqueue_versioned`
proposes work for the recorded case and input revision. `recover_current_state`
proposes work from eligible database state, including legacy stream entries
without recorded versions when both current versions are `1`. Review those
cases explicitly because the legacy messages carry no revision evidence. An
imported pending case without queue evidence, unusable classification, ambiguous
feedback, or protected review state requires an operator disposition. Existing
jobs keep their state, including failures that may need an authorized retry.

Record the SHA-256 of the exact plan file reviewed. This command prints it.

```sh
python -c 'import hashlib, sys; print(hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest())' classification-unread-001.plan.json
```

Set `REVIEWED_SHA256` to the recorded digest, then apply the reviewed file and
retain the result:

```sh
python -m app.services.legacy_queue_cutover apply classification-unread-001.plan.json --sha256 "$REVIEWED_SHA256" > classification-unread-001.result.json
```

Apply rechecks proposed entries against locked case rows, uses the existing
queue capacity limit and commits the page in one transaction. A proposed case
that changed requires a new plan. If a matching job already exists, apply reports
its identity and state. Repeated work from another page converges on the same
durable intent. Compare result counts with the reviewed plan and retain all
inventory, plan and result files privately. Process outstanding pages before
enabling traffic. The commands leave the legacy Redis stream and pending entries
in place and never copy raw stream feedback into a durable job.
