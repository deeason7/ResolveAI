# Managed demonstration deployment

Existing deployments must complete the [durable-job cutover](jobs.md#running-and-migration-boundary)
before starting the new API and workers. Adding the jobs table does not migrate
old stream work or reconcile stranded cases.

This is the existing alternative to the single-VM runbook
([deployment.md](deployment.md)). It splits the stack across managed services and
uses a smaller corpus. Provider plans, card requirements, storage limits, idle
policies and pricing vary. Confirm account limits and expected traffic
before deploying.

The release workflow publishes the `deploy` tree to the Space. Check the
Streamlit source branch separately. A push to that branch may update the
dashboard before the API release. Use only public/synthetic
data while the workflow and recovery limits in [architecture.md](architecture.md)
remain unresolved. Production examples skip local inference and send model
requests to the configured cloud provider.

## What runs where

```
Browser → Space HTTPS origin → nginx on 7860
                              ├─ /api/ → FastAPI on loopback 8000
                              └─ /     → Streamlit on loopback 8501
                                         (including WebSockets)
Streamlit → configured HTTPS Space origin → /api/
FastAPI and the supervised job worker → managed stores and inference
```

The [direct Space root](https://deeason-resolveai.hf.space/) serves the dashboard. A visitor can request
both services in one Space lifecycle. This avoids a second wake step at
Community Cloud. Keep the independently hosted dashboard available as a
fallback during validation. Its API still depends on the Space.

The dashboard derives its HTTPS origin from the first host in the
[Space runtime variables](https://huggingface.co/docs/hub/spaces-overview)
`HF_SPACE_HOST` or `SPACE_HOST`. Leave both provider values untouched.
The server-side dashboard uses this fixed address for authentication,
including secure refresh cookies. Confirm the Space can reach its own
public origin. Never use a visitor-supplied host or a third-party endpoint.
CORS can remain closed. Confirm the [demo account](access.md) is a viewer.

## Prerequisites

Accounts and credentials for these services are required. Choose current plans
from the providers' published terms; the table describes component roles only.

| Service | Holds |
|---------|-------|
| [Neon](https://neon.tech) | PostgreSQL business records and durable jobs |
| [Upstash](https://upstash.com) | Session state and request limits |
| [Qdrant Cloud](https://cloud.qdrant.io) | Narrative embeddings |
| [Neo4j Aura](https://neo4j.com/cloud/aura-free/) | Derived graph |
| [Hugging Face](https://huggingface.co) | API and coordinated PostgreSQL job worker |
| [Streamlit Community Cloud](https://streamlit.io/cloud) | Optional fallback dashboard |
| [Groq](https://console.groq.com) | Cloud classification and drafting |

---

## 1. Provision the managed backends

Create each service, then collect its connection details into a local
`.env.free` (copy `.env.free.example` — it documents every value):

- **Neon** → copy the connection string. Swap the driver to `postgresql+asyncpg://`
  and **drop** the `?sslmode=require` query (asyncpg ignores it); TLS is applied by
  `DB_REQUIRE_SSL=true` instead.
- **Upstash** → use the `rediss://` URL for TLS. Redis serves authentication
  and request limits. PostgreSQL owns the job queue.
- **Qdrant Cloud** → copy the cluster URL into `QDRANT_URL` and the key into
  `QDRANT_API_KEY`. Keep `QDRANT_COLLECTION` at its default for an existing
  installation until you have verified a
  [separate replacement](jobs.md#building-a-replacement-vector-collection).
- **Neo4j Aura** → save the generated password and `neo4j+s://` URI. Set
  `NEO4J_DATABASE` to the database name shown for the instance. Verify the
  target supports `apoc.path.subgraphAll` for graph traversal.
- **Groq** → copy the API key into `GROQ_API_KEY`.

---

## 2. Backend → Hugging Face Space

The root `Dockerfile` builds one image that runs nginx, Streamlit, the API and the hosted job
worker under `supervisord`. The worker handles all three job kinds in the same
process and restarts independently of the API. See the [job runner's timing and
recovery behavior](jobs.md#managed-space-worker).

1. Verify the existing Docker Space and its hardware entitlement. Creating a new compute Space may require a paid plan.
2. Add the Space front matter to the top of `README.md` on the revision it will
   build. The deployed GitHub branch `deploy` carries this header.
   ```yaml
   ---
   title: ResolveAI
   emoji: 🛠️
   colorFrom: indigo
   colorTo: blue
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
   `app_port: 7860` matches the public nginx listener.
3. Configure variables and secrets in the Space using `.env.free.example`.
   Use `ENVIRONMENT=production`, `JOB_BACKEND=postgres` and
   `LLM_SKIP_LOCAL=true` for this topology. Include `DB_REQUIRE_SSL`,
   `NEO4J_DATABASE`, distinct JWT secrets and the database and provider
   credentials. Keep credentials out of Git.
4. Prepare the target schema and seed data as described below before publishing
   the backend revision. Rehearse with isolated datastores and synthetic cases.
   Use a separate Space when the account has one available, or run the image
   with disposable services. The GitHub release workflow publishes to the live
   Space. Verify the deployed runtime and network separately from the rehearsal.

---

## 3. Seed the managed backends (once, from your machine)

Run these steps locally against the new managed target with the backend
development dependencies installed. The commands below use a virtual environment
at `backend/.venv`. For an existing instance, follow the
[durable-job cutover](jobs.md#running-and-migration-boundary) before migrating.

```bash
# From the repo root: fill in the managed endpoints, then load them into the env.
cp .env.free.example .env.free        # edit with your Neon/Upstash/Qdrant/Aura/Groq values
set -a; . ./.env.free; set +a

cd backend
export PYTHONPATH=.

# 1. schema on Neon (DB_REQUIRE_SSL=true applies TLS)
.venv/bin/alembic upgrade head

# 2. example sample size; verify database/index capacity for your selected plans
.venv/bin/python ../scripts/download_cfpb_data.py \
  --output /tmp/cfpb_30k.csv --limit 30000 --workdir /tmp/cfpb_wd

# 3. ingest into Neon (idempotent: ON CONFLICT DO NOTHING)
.venv/bin/python - <<'PY'
import asyncio
from app.services.data_ingestion import ingest_cfpb_csv
print(asyncio.run(ingest_cfpb_csv("/tmp/cfpb_30k.csv")))
PY

# 4. embed into Qdrant Cloud; measure runtime and completion on your hardware
.venv/bin/python ../scripts/populate_vector_db.py

# 5. seed the Aura graph (top 500 companies)
.venv/bin/python ../graph_seed/seed_graph.py --limit 500
```

Before step 5, choose the graph mode. For a historical dashboard follow the
[dedicated snapshot procedure](jobs.md#historical-graph-snapshots). The default
incremental mode can count a seeded complaint again on its first worker replay.

Inspect stage output and persisted state before retrying. The download,
extraction, and import paths have known interruption limits. Verify the expected
source and import counts before using a partially downloaded file.

---

## 4. Optional fallback on Streamlit Community Cloud

1. **New app** from your GitHub repo, reviewed dashboard branch, main file
   `frontend/app.py`. Select Python 3.11 in **Advanced settings**.
   Streamlit reads `frontend/requirements.txt` and `.streamlit/config.toml`.
   [Streamlit deployment setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
2. **Set the secret.** In *Advanced settings → Secrets*, paste (see
   `.streamlit/secrets.toml.example`):
   ```toml
   API_URL = "https://<your-space>.hf.space"
   ENVIRONMENT = "production"
   ```
   Streamlit exposes top-level secrets as environment variables, which is how the
   dashboard's `os.environ.get("API_URL")` reaches the Space. Keep HTTPS and
   certificate verification enabled: production refresh cookies carry `Secure`
   and will not be sent over HTTP. The client rejects an HTTP API_URL outside
   development.

---

## 5. Verify end to end

### Rehearse in isolation

Build the root Space image from the reviewed commit. Give the rehearsal its own
PostgreSQL, Redis, graph and vector fixtures and use synthetic cases. If a
separate hosted Space is available, point a staging Streamlit app at that
Space and select the same candidate revision. A local or CI rehearsal can
verify the image and workflow. Verify managed network connectivity separately.

Rehearse a backup and restore, worker restart, and dependency outage. For an
existing database with legacy Redis stream work, rehearse reconciliation with
synthetic or sanitized inputs and record the migration and recovery sequence.
[Queue reconciliation](jobs.md#plan-and-apply-reconciliation) ·
[Backup and recovery](backup_recovery.md)

### Verify runtime, session and job progress

Record the backend source SHA, frontend source SHA, database migration revision,
and observed results for the rehearsal. Repeat the approved checks after release.

1. Compare the Space build and runtime logs to the selected revision.
   Use `GET /api/v1/health` for liveness. Configure a separate readiness
   bearer secret and use `GET /api/v1/ready` to confirm the packaged source
   SHA, PostgreSQL connectivity, Alembic heads and Redis. Keep routine
   liveness checks independent of database probes.
2. In the browser, sign in as a provisioned viewer and open an uncached case.
   Let the access token expire and reload an uncached case to exercise HTTPS
   refresh. Log out and confirm the protected page requires sign-in again.
3. In the rehearsal, sign in as staff and exercise synthetic intake through
   classification, draft review and closure with inference disabled. Check
   status, attempts and age in **Workspace**. Verify index jobs separately
   and use known fixtures to confirm vector and graph reads. Follow
   [account provisioning](access.md) for viewer and staff access.

### Checking availability

The [Space dashboard](https://deeason-resolveai.hf.space/) and the
[Community Cloud dashboard](https://resolveaideeason.streamlit.app/) share an API.
A database or API failure can affect both. The December 18 deployment passed
viewer sign-in, dashboard reads and sign-out on both hosts after startup.

1. Read the [Space runtime](https://huggingface.co/api/spaces/Deeason/resolveai/runtime)
   before opening either dashboard. Record the UTC time and stage.
2. Open the direct dashboard once in a fresh browser. Record time to the demo
   button and password field. Record any manual refresh or wake click as an
   interruption. Check the runtime again.
3. Select **Launch the demo** once. Verify the reference date and recent
   activity, then exit the demo. Separately verify the Community Cloud link.
4. Check [API health](https://deeason-resolveai.hf.space/api/v1/health)
   and the [release workflow](../.github/workflows/deploy.yml) for dependency
   readiness. A successful health response alone only confirms API liveness.

After a scheduled check, review both the result and the elapsed time since
the previous success. Report missing visits separately. A run that starts
in RUNNING cannot verify wake-up from SLEEPING. See the
[GitHub scheduler limitations](https://docs.github.com/en/actions/how-tos/troubleshoot-workflows).

### Cold starts and stalled jobs

Test the [direct Space URL](https://huggingface.co/docs/hub/spaces-embed)
in a clean browser after observing a sleeping runtime via provider metadata.
Make the first request to `/` without a prior health probe. Record whether
hosting resumes without a click, time to the password input, WebSocket
connection, viewer access and dashboard data. Require a real hosted pass
before switching public links. A platform error before the gateway starts
is outside the container's control.

Once nginx accepts traffic, a temporary startup failure on `/` returns a
non-cacheable 503 page. It checks the root with HEAD for up to about 90
seconds and opens the dashboard when available. It never retries credentials
or case changes. Deep links do not run this startup check. If it times out,
inspect all four supervised processes and the public HTTPS connection.

For the fallback dashboard,
[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
documents hibernation after 12 hours without traffic. If the hosting page
offers a wake button, use it first. Dashboard code runs only after that step.
[Hugging Face CPU Basic](https://huggingface.co/docs/hub/spaces-gpus#set-a-custom-sleep-time)
documents a 48-hour inactivity threshold and automatic restart on a visit.
Measure each startup separately. Neither threshold guarantees uptime.

The login page checks `GET /api/v1/auth/capabilities` before submitting
credentials. A transient gateway error or timeout can trigger up to five
retries with increasing delays within a 30-second read budget. This budget
limits retries and does not guarantee total page load time. **Retry connection**
rechecks settings without replaying a login. A missing endpoint requires
checking the API version before rolling out this dashboard. Verify the
endpoint returns HTTP 200 with a boolean `public_registration_enabled` on
the target API before updating the Streamlit source branch. Test a cold
viewer launch and confirm one login submission. See [startup tests](testing.md#dashboard-startup).

A Streamlit page and its backend can start at different times. When the page
reports an unavailable API or a timeout, record the time and inspect the
Streamlit status, the Space runtime status and the Space build and application
logs. Check the HTTPS `API_URL` and certificate if the Space reports it is
running. Compare the first and subsequent response times with each platform's
runtime state to distinguish a cold startup from an ongoing dependency failure.
Keep certificate verification enabled.

When the API answers and jobs stop progressing, inspect worker startup logs,
PostgreSQL connectivity and the oldest unfinished job. The durable queue retains
committed work while workers are paused. Once workers resume, they can claim
available work and reclaim expired leases within the configured attempt budget.
See [job ownership and retries](jobs.md#ownership-and-retries).

## Releasing

Check the actual Streamlit source branch before pushing. If it follows
`main`, first integrate a tested release that retains the incumbent
dashboard and dependency files. Run [both client checks](testing.md#deployment-verification).
Verify that the current dashboard can still sign in and refresh against
the new API before advancing the frontend. A deployment branch push alone
does not establish which client or backend is serving.

Configure `HF_TOKEN` with Space write access and a separate `READINESS_TOKEN`
in GitHub Actions secrets. The Space needs the same readiness secret.
Keep both out of the repository. Complete the rehearsal before tagging. Set `RELEASE_SHA` to the reviewed
commit on `origin/main` and `RELEASE_TAG` to a new version tag beginning
with `v`. Pushing that tag triggers the
[release workflow](../.github/workflows/deploy.yml).

```bash
: "${RELEASE_SHA:?Set the reviewed commit SHA}" "${RELEASE_TAG:?Set a new v-prefixed release tag}"
git fetch origin main &&
  git merge-base --is-ancestor "$RELEASE_SHA" origin/main &&
  git tag -a "$RELEASE_TAG" "$RELEASE_SHA" -m "Release $RELEASE_TAG" &&
  git push origin "refs/tags/$RELEASE_TAG"
```

The workflow runs lint, tests, PostgreSQL integration, Compose image builds,
and a separate build of the root Space image. It checks that the selected
commit is on `main`, then prepares `deploy` from the checked source. The
prepared commit retains the Space front matter, records the source SHA in
`backend/BUILD_REVISION`, and preserves deployment history. Publishing it
to the Space triggers a rebuild. After the build, verify the protected
readiness response and repeat the approved browser and job checks.

The workflow checks the running source SHA, PostgreSQL, schema, Redis
and access settings for up to 15 minutes. For this demo, the access
endpoint must return `public_registration_enabled` as JSON `false`.
Inspect the run summary for the source and destination commits. Verify
the viewer and staff flows in a browser before promoting the UI.

The first conversion accepts only the reviewed legacy deployment tip.
Later releases verify the previous stamped tree and ancestry, then derive
the new tree without merging application files. Both pushes require a
fast-forward. If GitHub advances but the Space push fails, inspect the
two remote tips and rerun the same release. The generator reuses the
existing commit when source and tree match. If either history diverges,
stop and review the unexpected changes. Never force-push to bypass the check.
For failure after migration, preserve committed jobs and use a schema-compatible
forward fix as described in [queue recovery](jobs.md#running-and-migration-boundary).

## Backups

PostgreSQL contains irreplaceable business identities and relationships, including
complaint UUIDs, users, labels, drafts, telemetry and review records. Downloading the
same public corpus again does not recover those UUIDs or reconnect child records.
Vector and graph stores are derived; rebuild them only after restoring the database.

Use a full logical PostgreSQL backup with a compatible `pg_dump` client, secure
credentials, a manifest/checksum and a restore drill into an isolated empty target.
See [the operational backup direction](deployment.md#operations). Use a client
matching the server major version; client setup effort is not a reason to omit
authoritative complaint rows. Never tar a running PostgreSQL data directory.

Legacy `backup_state.py` exports defaulted to omitting complaints. Treat those
archives as partial; re-ingesting the corpus and skipping conflicting IDs is not
a verified recovery procedure. Do not override schema checks or merge into a
nonempty target to make a restore appear successful. Use the verified version 2
[archive procedure](backup_recovery.md) for new backups; this does not repair old archives.

Backup files contain sensitive account and complaint data. Keep them outside Git,
restrict access, and prove that representative identities, relationships and draft
history survive restoration before relying on an archive.

## Capacity and inactivity

Measure database connections and worker polling, storage, Redis command usage
and inference tokens against the selected plans. Check each provider's current
pause, archival and deletion terms and record how to resume service. Keep
verified backups outside the provider. A successful scheduled request records
that endpoint's response at one point in time. Use the runtime and job checks
above to assess availability and worker progress.

## Revised account and archive procedures

Before enabling a public deployment, follow [account provisioning](access.md)
for the viewer demo and explicitly selected staff users. Existing roles are not
automatically remediated by changing the default registration role.

Use the [version 2 backup/restore procedure](backup_recovery.md) for complete
application archives. It includes complaints by default, requires a matching
empty restore target, and removes the legacy --force/partial-restore behavior.
Hosted access, backup scheduling and production recovery still need verification.
