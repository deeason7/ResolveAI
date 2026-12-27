# Deployment

Existing deployments must complete the [durable-job cutover](jobs.md#running-and-migration-boundary)
before starting the new API and workers. Adding the jobs table does not migrate
old stream work or reconcile stranded cases.

This is the runbook for putting ResolveAI on a public URL. It uses a separate
production Compose file (`docker-compose.prod.yml`) that differs from the dev
stack. This describes configuration, not a production-readiness certification.
Before a public release, verify access roles, session transport, recovery and the
known workflow limitations in [architecture.md](architecture.md).

## Local access and labeling

Development Compose binds published ports to `127.0.0.1`. Open the dashboard
on port 8511 and the API on 8010 from the Docker host. PostgreSQL (5433),
Redis (6380), Qdrant (6334), Neo4j (7475 and 7688) and Ollama (11435) use the
same loopback boundary. Containers continue to use service names and internal
ports. Recreate existing containers to apply changes to ports and mounts.

The CPU and GPU overlays for the production stack add a loopback API mapping
at `127.0.0.1:8000` for diagnostics. For remote diagnostics use an SSH tunnel,
for example `ssh -N -L 18000:127.0.0.1:8000 user@host`, then check
`http://127.0.0.1:18000/api/v1/health`. Keep the dashboard on its private
HTTPS route to the API. The base production stack exposes only Caddy.

The serving API does not mount the developer's AWS directory. Keep credentials
out of shared environment files and mounted project folders. For an authorized
Bedrock labeling job, set `LABEL_CREDENTIALS` to the absolute path of a
dedicated, short-lived AWS credentials file outside the checkout, with a
`[default]` profile readable by the container user. Review provider cost and
data handling first. The example sends a complaint to Bedrock and writes a
label to the configured development database. Start the database and apply
migrations beforehand. The one-off `labeling` service includes the Bedrock
SDK and mounts the training directory. It is excluded from normal startup.
Rebuild this target after backend or dependency changes.

```sh
test -f "${LABEL_CREDENTIALS:?Set the dedicated credentials file}" &&
  docker compose run --rm --build --no-deps \
    --volume "$LABEL_CREDENTIALS:/run/label-credentials:ro" \
    --env AWS_SHARED_CREDENTIALS_FILE=/run/label-credentials \
    --env PYTHONPATH=/app labeling python /fine_tuning/01_prepare_labels.py \
    --provider bedrock --limit 1
```

## What the production stack looks like

```
                 :80 / :443
internet ──────────────────▶  Caddy  ──▶  frontend (Streamlit)
                              (TLS)              │  server-side
                                   Caddy :8443 (private HTTPS)
                                                 ▼
                                               api (FastAPI)
                                                 │
                    ┌────────────┬───────────────┼───────────────┐
                    ▼            ▼               ▼               ▼
                 postgres      redis          qdrant           neo4j
                 (+ classification-worker, resolution-worker, index-worker)
```

- **Only Caddy is published** (80/443). The API and every datastore stay on the
  internal Docker network with no host ports. The browser never talks to the API
  directly — Streamlit calls it server-side. Network isolation is only one
  part of access control; it does not replace API authorization. (`ENVIRONMENT=production` also leaves the API's
  CORS allow-list empty, which is correct here.)
- **Streamlit uses verified HTTPS for API sessions.** Compose sets `API_URL` to
  `https://DOMAIN:8443` and registers `DOMAIN` as a network alias for Caddy. The
  private listener uses the domain certificate; port 8443 has no host mapping.
  This lets the server-side HTTP cookie jar send production `Secure` refresh
  cookies. Keep `--env-file .env.production` on every Compose command so DOMAIN
  is interpolated; a missing DOMAIN fails configuration.
- **Caddy provisions and renews TLS automatically** from Let's Encrypt for your
  domain. No certbot, no cron.
- **The PostgreSQL job workers run as services** (`classification-worker`,
  `resolution-worker`, `index-worker`) with `restart: unless-stopped`.
  Development Compose also includes the three worker services.
- **Ollama is opt-in.** The production example uses cloud classification
  (`LLM_SKIP_LOCAL=true`). Provider pricing, quotas and data handling need review. A bigger box can
  run the local 3B with `--profile local-llm` (and `LLM_SKIP_LOCAL=false`).

## Prerequisites

- A Linux server with a public IP and enough capacity for the selected corpus
  and services. Ubuntu 22.04 on DigitalOcean is the historical example below.
- A domain (or subdomain) you can point an `A` record at.
- A `GROQ_API_KEY` for cloud classification/drafting; verify current provider terms.

---

## The server

The historical example uses a **DigitalOcean** 4 GB / 2 vCPU VM. This is not a
measured capacity recommendation. Check current pricing and workload memory use.
Source and public corpus scripts cannot recreate accounts, complaint UUIDs, labels,
drafts or review history. Keep verified database backups outside the VM.

1. **Create the droplet.** Ubuntu 22.04 (x64), Basic **4 GB / 2 vCPU**, in the
   region nearest you (e.g. Bangalore `BLR1`). Add your SSH public key during
   creation. Configure the firewall explicitly for the intended exposed ports.

2. **Give a 4 GB box headroom.** It's tighter on RAM than a large VM, so:
   - Keep the default **Groq-only** path (don't enable `local-llm`; Ollama + a
     3B model won't fit).
   - Cap Neo4j's memory so it can't OOM the box — add to the `neo4j` service
     `environment:` in `docker-compose.prod.yml`:
     ```yaml
     NEO4J_server_memory_heap_max__size: 512m
     NEO4J_server_memory_pagecache_size: 512m
     ```
   - Add swap as a safety net:
     ```bash
     sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
     sudo mkswap /swapfile && sudo swapon /swapfile
     echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
     ```

3. **Install Docker:**
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker "$USER" && newgrp docker
   ```

4. **Point DNS at the box.** Create an `A` record for your domain → the droplet's
   public IP, and *wait for it to resolve* (`dig +short your.domain`) before
   bringing Caddy up — the TLS challenge fails if the name doesn't resolve yet.

5. **Clone, configure, launch** (see [Bring-up](#bring-up) below).

---

## Bring-up

For a fresh installation, clone the repository on the server and check out the
reviewed release. Existing installations follow [Operations](#operations).

```bash
git clone https://github.com/deeason7/ResolveAI.git && cd ResolveAI
git switch --detach "${RELEASE_SHA:?Set the reviewed commit SHA}"

cp .env.production.example .env.production
# Edit .env.production: set DOMAIN + ACME_EMAIL, your GROQ_API_KEY, and a fresh
# random string for every __change_me__ (generate with: openssl rand -hex 32).
# Keep the paired values in sync (POSTGRES_PASSWORD/DATABASE_URL,
# REDIS_PASSWORD/REDIS_URL, NEO4J_PASSWORD/NEO4J_AUTH).

docker compose --env-file .env.production -f docker-compose.prod.yml build api frontend
docker compose --env-file .env.production -f docker-compose.prod.yml up -d --wait postgres
docker compose --env-file .env.production -f docker-compose.prod.yml run --rm --no-deps api alembic upgrade head
docker compose --env-file .env.production -f docker-compose.prod.yml up -d --no-build
```

Use the publicly resolvable domain alone for `DOMAIN` (no scheme, path or port).
Caddy must obtain a trusted certificate before sign-in can succeed. HTTPS client
verification stays enabled; a staging certificate deliberately fails that check.
The private alias does not add a public API route. See the official
[Caddy site-address rules](https://caddyserver.com/docs/caddyfile/concepts) and
[Compose aliases](https://docs.docker.com/reference/compose-file/services/#aliases).

The explicit build creates `resolveai/api:latest` for the API and all three
workers. The migration command initializes the schema before those processes
start. Resolve any build or migration failure before running the next command.

For a new disposable installation, inspect the seed script and run it with the
production Compose interpolation file. Set `SEED_ROWS` for the available capacity.

```bash
COMPOSE_ENV_FILES=.env.production ./scripts/seed_all.sh
```

The script reapplies migrations, downloads and ingests the CFPB corpus, populates
Qdrant and seeds the graph. Verify each stage and its persisted output before
retrying an interrupted run. Visit the site's HTTPS URL once Caddy has obtained
a trusted certificate.

## Verify session transport before release

From the frontend container, request the private API without suppressing certificate
checks:

```bash
docker compose --env-file .env.production -f docker-compose.prod.yml exec frontend python -c 'import os, httpx; r = httpx.get(os.environ["API_URL"] + "/api/v1/auth/capabilities", timeout=10); r.raise_for_status(); print(r.status_code)'
```

Sign in using a synthetic provisioned account, allow its short-lived access token
to expire, then reload an uncached case. Verify refresh succeeds and logout ends
the session. The cookie remains in the per-session server-side client, not the
browser. Verify that host port 8443 is unreachable externally. Unit transport
tests exercise Secure-cookie selection, but do not establish certificate issuance,
Docker routing, browser behavior or live renewal; record this deployment drill.
A local Caddy 2.8.4 drill with a temporary CA and synthetic upstream verified the
private/public routes, certificate rejection and Secure-cookie transport. It did
not exercise public ACME or the actual application release image.

## Operations

Inspect service logs using the production Compose file.

```bash
docker compose --env-file .env.production -f docker-compose.prod.yml logs --tail 100 caddy frontend api classification-worker resolution-worker index-worker
```

For an existing installation, rehearse the upgrade against an isolated restore
of a verified backup. Record the current application and schema revisions,
fetch the reviewed release and follow its migration and recovery procedure.
The transition from Redis streams additionally requires the documented
[durable-job cutover](jobs.md#running-and-migration-boundary) before enabling the
new API and workers.

After starting the reviewed version, verify HTTPS session transport and process
a synthetic case with a staff account in the rehearsal. Check the case result
and the classification, resolution and index jobs used by that case. Record the
deployed revision, schema revision and results of the live checks.

- **Back up PostgreSQL logically.** Do not tar a running PostgreSQL data directory;
  the removed live-volume recipe did not establish a consistent recoverable backup.
  Use `pg_dump` with a client matching the server major version, an identified
  source database and a custom-format output (`--format=custom`). Connect using
  protected libpq credentials/service configuration rather than pasting secrets
  into shell history. See the [PostgreSQL pg_dump documentation](https://www.postgresql.org/docs/current/app-pgdump.html).
- Record server/client versions, application revision, schema revision, completion
  status and an archive checksum. Store the archive securely outside the host;
  it contains account data, password hashes and complaint content.
- Prove recovery with `pg_restore --exit-on-error` into a separate empty database,
  then verify complaint IDs, foreign keys, draft history and representative reads.
  Rebuild derived indexes only after database recovery. Record duration; no
  recovery-time guarantee is established yet. Never test restore over live data.
- Old `backup_state.py` exports may omit complaints and their UUIDs. Re-importing
  the public corpus creates new identities and does not repair those archives.
  Preserve them as partial evidence, not a full recovery source.

## Troubleshooting

- **Certificate never issues / site shows a TLS error.** Check, in order: the
  `A` record resolves (`dig +short your.domain`), ports 80 **and** 443 are open
  in your cloud firewall, and `ACME_EMAIL`/`DOMAIN` are set in `.env.production`.
  Watch `docker compose --env-file .env.production -f docker-compose.prod.yml logs -f caddy`. While testing
  repeatedly, switch to Let's Encrypt staging to avoid consuming issuance quotas — add `acme_ca https://acme-staging-v02.api.letsencrypt.org/directory`
  to the global options block in `Caddyfile`, then remove it for the real cert.
- **Sign-in reports an unavailable API or TLS failure.** Verify Caddy has issued
  a trusted certificate, `DOMAIN` is the same hostname in both containers, and the
  Compose invocation includes `--env-file .env.production`. Run the private HTTPS
  check above. Do not change `Secure` to false or turn certificate verification off.
- **App loads but hangs on "Please wait…".** That's the Streamlit WebSocket
  being blocked. Confirm Caddy proxies WebSockets to `frontend:8501` and inspect
  logs. The current image disables CORS/XSRF protections; treat this as an
  outstanding configuration review, not a recommended blanket fix.
- **A container is killed with exit code 137.** Out of memory — apply the Neo4j
  memory caps + swap above, and stay on the Groq-only default (don't enable
  `local-llm`).

## Revised account and archive procedures

Before enabling a public deployment, follow [account provisioning](access.md)
for the viewer demo and explicitly selected staff users. Existing roles are not
automatically remediated by changing the default registration role.

Use the [version 2 backup/restore procedure](backup_recovery.md) for complete
application archives. It includes complaints by default, requires a matching
empty restore target, and removes the legacy --force/partial-restore behavior.
Hosted access, backup scheduling and production recovery still need verification.
