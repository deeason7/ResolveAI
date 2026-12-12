# Managed demonstration deployment

Existing deployments must complete the [durable-job cutover](jobs.md#running-and-migration-boundary)
before starting the new API and workers. Adding the jobs table does not migrate
old stream work or reconcile stranded cases.

This is the existing alternative to the single-VM runbook
([deployment.md](deployment.md)). It splits the stack across managed services and
uses a smaller corpus. Provider plans, card requirements, storage limits, idle
policies and pricing have not been reverified; no zero-cost or availability
promise is made. Confirm current account limits before deploying.

The hosting configuration uses the `deploy` branch. Local changes do not update
hosted behavior until a reviewed deployment completes. Use only public/synthetic
data while the workflow and recovery limits in [architecture.md](architecture.md)
remain unresolved. Production examples skip local inference and send model
requests to the configured cloud provider.

## What runs where

```
                Streamlit Community Cloud
 internet ───▶  frontend (Streamlit)  ── server-side ──▶  Hugging Face Space
                                                          ├─ api (FastAPI)
                                                          ├─ classification-worker
                                                          ├─ resolution-worker
                                                          └─ index-worker
                                                              │  (one container,
                                                              │   supervisord)
                    ┌──────────────┬──────────────┬──────────┴─────┐
                    ▼              ▼              ▼                ▼
                 Neon           Upstash       Qdrant Cloud      Neo4j Aura
                 (Postgres)     (Redis)       (vectors)         (graph)
                                                   LLM ▶ Groq (configured plan)
```

The browser only ever talks to Streamlit; Streamlit calls the Space's API
server-side. That's why `ENVIRONMENT=production` leaving the API's CORS allow-list
empty is correct here too — there's no cross-origin browser call to permit.

## Prerequisites

Accounts and credentials for these services are required. Choose current plans
from the providers' published terms; the table describes component roles only.

| Service | Holds |
|---------|-------|
| [Neon](https://neon.tech) | PostgreSQL business records |
| [Upstash](https://upstash.com) | Session state and request limits |
| [Qdrant Cloud](https://cloud.qdrant.io) | Narrative embeddings |
| [Neo4j Aura](https://neo4j.com/cloud/aura-free/) | Derived graph |
| [Hugging Face](https://huggingface.co) | API and three workers |
| [Streamlit Community Cloud](https://streamlit.io/cloud) | Dashboard |
| [Groq](https://console.groq.com) | Cloud classification and drafting |

---

## 1. Provision the managed backends

Create each service, then collect its connection details into a local
`.env.free` (copy `.env.free.example` — it documents every value):

- **Neon** → copy the connection string. Swap the driver to `postgresql+asyncpg://`
  and **drop** the `?sslmode=require` query (asyncpg ignores it); TLS is applied by
  `DB_REQUIRE_SSL=true` instead.
- **Upstash** → use the `rediss://` URL for TLS. Redis serves authentication
  and request limits. The durable workers poll PostgreSQL at `JOB_POLL_SECONDS`.
- **Qdrant Cloud** → copy the cluster URL into `QDRANT_URL` and the key into
  `QDRANT_API_KEY`.
- **Neo4j Aura** → save the generated password at creation (shown once), then copy
  the `neo4j+s://` URI. Aura ships **APOC Core**, which is all the graph code uses
  (`apoc.path.subgraphAll`) — no extra plugins to enable.
- **Groq** → copy the API key into `GROQ_API_KEY`.

---

## 2. Backend → Hugging Face Space

The root `Dockerfile` builds one image that runs the API and three PostgreSQL job workers
together under `supervisord` (this topology uses a single container; each program
restarts independently). To deploy:

1. **Create a Space** with the Docker SDK and hardware appropriate to the workload.
2. **Give it the code.** Add the Space as a git remote and push the `deploy`
   branch to it. Replace `YOUR_HF_USER` and `YOUR_SPACE` with the target Space
   coordinates. The Space builds from the repository root.
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_HF_USER/YOUR_SPACE
   git push --force space deploy:main
   ```
   Only the first push is manual — after that, releases ship themselves
   (see *Releasing* below).
3. **Add the front-matter.** HF needs a YAML header at the top of `README.md` on
   the branch it builds. Prepend this on `deploy`:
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
   `app_port: 7860` matches the `PORT` the Dockerfile sets and uvicorn binds.
4. **Set the secrets.** In the Space's *Settings → Variables and secrets*, add
   every key from your filled `.env.free` (DATABASE_URL, DB_REQUIRE_SSL, REDIS_URL,
   QDRANT_URL/QDRANT_API_KEY, NEO4J_URI/USER/PASSWORD, GROQ_API_KEY, the JWT
   secrets, ENVIRONMENT=production, and the two WORKER_* knobs).

> Confirm the current hosting plan's idle/pause behavior. Paused workers do not
> process queued complaints; a successful frontend load does not prove worker progress.

---

## 3. Seed the managed backends (once, from your machine)

`seed_all.sh` drives a local Compose stack, so it doesn't fit the all-managed
topology. Instead, run the same five steps locally, pointed at the managed
endpoints. You need the backend dev environment (`cd backend && pip install -e
".[dev]"`).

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

Inspect stage output and persisted state before retrying. The download,
extraction, and import paths have known interruption limits. Verify the expected
source and import counts before using a partially downloaded file.

---

## 4. Frontend → Streamlit Community Cloud

1. **New app** from your GitHub repo, branch **`deploy`**, main file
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

### Rehearse on staging

Use a separate staging Space and Streamlit app for the same candidate revision.
Give staging its own PostgreSQL and Redis targets, derived stores and application
secrets. Point Streamlit's `API_URL` at the staging Space. Set the candidate
branch explicitly for the staging dashboard. The `v*` release workflow targets
the existing hosted deployment.

Before promotion, record the candidate SHA and the installed migration revision.
Rehearse a backup and restore, then exercise intake through closure in a browser
with synthetic data and inference disabled. Verify viewer permissions, job
progress after a worker restart, and API behavior during a dependency outage.
For an existing database with legacy stream work, rehearse reconciliation with
representative synthetic or sanitized fixtures. Record the rollback or forward
recovery sequence before the live cutover.
[Queue reconciliation](jobs.md#plan-and-apply-reconciliation) · [Backup and recovery](backup_recovery.md)

### Smoke the hosted demo

Open the Streamlit URL with an explicitly provisioned viewer account for browsing
and a staff account for the synthetic write checks. Registration does not grant
staff access. Then:

- The **Board** / **Triage** pages load complaints → Neon is connected.
- **Workspace → enqueue a small classification batch** → PostgreSQL jobs + the Space's
  classification worker are wired; watch a complaint move to *classified* /
  *escalated*.
- A complaint's **Similar** list returns matches → Qdrant Cloud is populated.
- A **company profile** / graph view renders → Aura + APOC are working.

Sign in with a synthetic account, let its access token expire, then reload an
uncached case to verify refresh over HTTPS. Log out and confirm sign-in is required
again. These are deployment checks; the unit cookie tests are not browser or live
hosting verification.

If a page reports "API unavailable or timed out", inspect the HTTPS `API_URL`
secret, certificate and Space startup state. Requests have bounded timeouts, so a
cold start may require another attempt. Do not disable certificate verification.

## Releasing

`deploy` is `main` plus the front-matter above — nothing else. Pushing a version
tag hands the rest to CI (`.github/workflows/deploy.yml`). After the release
review, set `RELEASE_TAG` to the selected unused `v*` tag and `RELEASE_SHA` to
the tested commit on `main`. Publish that tag explicitly.

```bash
git tag -a "$RELEASE_TAG" -m "ResolveAI $RELEASE_TAG" "$RELEASE_SHA" &&
  git push origin "refs/tags/$RELEASE_TAG"
```

The workflow runs lint, tests, Compose image builds, and a separate build of the
root Space Dockerfile. After those checks pass, it requires the tagged commit to
be on `main`, merges the commit into `deploy`, then force-pushes `deploy` to the
Space's `main` to trigger a rebuild. The tag triggers remote publication. Space
startup and post-deploy readiness still need verification after publication.

It needs one secret, `HF_TOKEN` — a Hugging Face token with **write** access to
the Space, under *Settings → Secrets and variables → Actions*. Without it the
job fails at the publication step. Inspect remote branch and hosting state
before retrying a failed release.

A merge conflict fails the run; inspect the actual conflicting paths, which may
include `README.md` where the front-matter lives. Fix it locally, push `deploy`, and
re-run the workflow from the Actions tab.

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

Measure storage, Redis command usage and inference tokens against the selected
plans. Polling settings reduce idle traffic but do not eliminate backlog growth or
provider limits. Define an observable failure path for suspended services; a page
load or `GET /health` only proves the process answered, not that datastores and
workers are functioning.

Check each provider's current pause, archival and deletion terms. Keep backups
outside the provider and record recovery steps. Do not rely on scheduled keepalive
requests as a guarantee against deletion or a substitute for a verified restore.

## Revised account and archive procedures

Before enabling a public deployment, follow [account provisioning](access.md)
for the viewer demo and explicitly selected staff users. Existing roles are not
automatically remediated by changing the default registration role.

Use the [version 2 backup/restore procedure](backup_recovery.md) for complete
application archives. It includes complaints by default, requires a matching
empty restore target, and removes the legacy --force/partial-restore behavior.
Hosted access, backup scheduling and production recovery still need verification.
