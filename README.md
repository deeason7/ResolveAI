# ResolveAI — Complaint Triage and Review

ResolveAI is a prototype for reviewing consumer financial complaints: prioritize a
queue, inspect similar public cases, generate a draft and review it. It combines a
FastAPI backend, PostgreSQL and a Streamlit interface with optional model inference.

[Hosted demo](https://resolveaideeason.streamlit.app/) ·
[Direct Space dashboard](https://deeason-resolveai.hf.space/) ·
[Architecture](docs/architecture.md) · [Product scope](docs/product_scope.md) ·
[Demo walkthrough](docs/demo_script.md) ·
[Starting a sleeping demo](docs/deployment-free.md#cold-starts-and-stalled-jobs)

Both dashboards use the same hosted API. Free hosting can sleep. Allow time
for startup before selecting **Launch the demo**. See the
[availability checks](docs/deployment-free.md#checking-availability).

The demo is for public historical records and synthetic submissions. Hosting
availability, loaded record counts and account roles must be verified against the
deployed revision. A public complaint is an allegation; a company response label
is not proof that the customer's problem was resolved.

## What works, and what the prototype does not prove

The API supports complaint intake, classification, similarity lookup, automated
drafting and staff-authored responses. Reviewers can request regeneration of an
automated draft or save a new response revision themselves. Similarity results
show earlier public reports. A dated source match only confirms that a draft
used a supplied reference. [Review limits and examples](docs/architecture.md#checks-and-human-review)
explain what reviewers must check.
The dashboard includes triage, case details, aggregates, a graph explorer, logged
model usage and a workspace for staff-triggered batches.

Staff can submit a synthetic complaint, triage it, draft a response, and review
and export the approved revision during a provider outage. Separate actions record
simulated delivery and close the case with an explicit outcome. Legacy `resolved`
rows retain an unknown-outcome marker.
[Saved response workflow](docs/review_concurrency.md#reviewer-behavior)

## Current pipeline

```mermaid
flowchart LR
    A[Complaint API] --> PG[(PostgreSQL)]
    PG --> Q[Durable jobs]
    Q --> W[Classification worker]
    W --> L[Configured local or cloud model]
    W --> PG
    W --> Q
    Q --> I[Index worker]
    I --> V[(Qdrant)]
    I --> G[(Neo4j)]
    Q --> R[Drafting worker]
    R --> V
    R --> G
    R --> L
    R --> C[Pattern checks and tone judge]
    C --> UI[Human review]
    UI --> PG
```

PostgreSQL commits business records and durable job intent together. Workers use
renewable leases and version checks to fence late results. Qdrant and Neo4j contain
derived search/context information. External calls can repeat after a crash;
existing deployments still require a [legacy queue cutover](docs/jobs.md).

Local inference requires an installed compatible model. Both production environment
examples set `LLM_SKIP_LOCAL=true`, using cloud inference by default. Total
provider failure now records classification as unavailable, with unknown urgency
for new cases and visible manual-triage work. Prior labels survive failed
reclassification but are marked stale; automatic drafting is blocked. Legacy
provenance stays unknown. Staff can save labels and a reason from the complaint
detail page.
[Classification outcomes and manual triage](docs/classification.md)

## Dashboard

| Page | Current capability |
|---|---|
| Dashboard | Volume, date windows, classification coverage, product/company aggregates |
| Intake | Staff submission of synthetic complaints and direct access to the saved case |
| Triage Queue | Separate staff views for ready, blocked, processing, completed, legacy and public records. Each row gives a reason and next step. |
| Complaint Detail | Manual triage, response revisions, exact approval, audited export and simulated case completion |
| Analytics | Trends, company complaint counts and recorded severity |
| Graph Explorer | Company/product/issue/reference relationships |
| LLMOps Observatory | Logged usage, estimated cost, latency and violations; incomplete attempt coverage |
| Workspace | Case counts, durable job backlog/failures and staff batch/retry controls |

In **Triage Queue**, staff start with **Ready for staff**. Open **Blocked**
for failed work and stale drafts, including cases that can continue manually.
The general viewer queue can include public imports. The [queue contract](docs/api_reference.md#staff-queue-views)
explains how the server chooses each group. The dashboard labels cached
results and offers refresh controls. Refreshing the display reads existing
data. A similarity refresh can recompute an embedding. Refreshing leaves the stored indexes unchanged.

## Model experiment and checks

The repository includes QLoRA training, evaluation, GGUF export and Ollama serving
scripts for Qwen2.5-3B-Instruct. The available evaluation splits overlap: 185 of
995 test narratives also occur in training. The historical scores therefore do
not establish generalization. The baseline prompt also omits the complete output
contract, and labels are teacher-generated rather than independently established
gold. [The fine-tuning guide](docs/fine_tuning_guide.md) preserves the historical
numbers, explains the macro-F1 reporting difference, and defines a fair rerun.

Draft checks cover structural keywords, selected prohibited phrases, numeric
PII patterns, exact matches to dated source excerpts and model-scored tone.
An omitted check can be skipped or unavailable. Reviewers still need to assess
facts, applicability and sensitive data. A cloud provider can receive the
narrative and context before output redaction.

## Stack

| Component | Role | Development host port |
|---|---|---|
| FastAPI | API, authentication, authorization and rate limits | 8010 |
| PostgreSQL 16 | Business records | 5433 |
| Redis 7 | Session state and request limits | 6380 |
| Qdrant | 384-dimensional narrative similarity search | 6334 |
| Neo4j 5 + APOC | Seeded relationship/reference graph | 7475 / 7688 |
| Ollama | Optional local model serving | 11435 |
| Streamlit | Reviewer interface | 8511 |

## Local setup

Use Docker Engine/Desktop with Compose v2. Capacity depends on corpus size and
whether local inference is enabled. Use synthetic data initially.

```bash
git clone https://github.com/deeason7/ResolveAI.git
cd ResolveAI
cp .env.example .env
```

Set distinct random credentials and JWT secrets in `.env`. For a new local
database, wait for PostgreSQL and apply the schema before starting the app and
workers.

```bash
docker compose up -d --wait postgres &&
  docker compose run --build --rm --no-deps api alembic upgrade head &&
  docker compose up -d
```

The dashboard is at <http://localhost:8511> and API documentation at
<http://localhost:8010/api/docs>. The stack starts empty. Staff and demo access require
explicit account provisioning; public self-registration must not confer staff
privileges. A viewer can inspect records but cannot submit, enqueue or approve. Follow
[account provisioning](docs/access.md) to preview and create the intended staff
and viewer accounts; production registration is disabled by default.

The data scripts are `scripts/download_cfpb_data.py` (public corpus download),
`scripts/populate_vector_db.py` (embeddings), and `graph_seed/seed_graph.py`
(derived graph). Corpus import uses the admin-only bulk-import API. The downloader's
sample limit is a configuration choice, not evidence that a deployment contains or
has processed that many records. Confirm import/rebuild completion before retrying
an interrupted run; the current ingestion path has known restart limits.

Model work requires either a compatible Ollama model or a configured cloud key.
Development Compose includes all three workers. Start or restart their services with:

```bash
docker compose up -d classification-worker resolution-worker index-worker
```

## Development and deployment

```bash
cd backend
uv sync --locked --extra dev --python 3.11
uv run --no-sync pytest tests/ -v
uv run --no-sync ruff check . ../frontend ../scripts
uv run --no-sync ruff format --check . ../frontend ../scripts
```

The fast suite uses SQLite and injected fakes. CI also exercises PostgreSQL
migrations and recovery, Streamlit rendering, installed image contents and
the local Space process during dependency outages. Hosted behavior and browser
navigation require separate verification. See [testing](docs/testing.md) and
[complete backup recovery](docs/backup_recovery.md) for reproducible commands.

[VM deployment](docs/deployment.md) and [managed deployment](docs/deployment-free.md)
describe the existing configurations and recovery limits. Verify provider terms,
quotas and costs before deploying; no zero-cost or uptime guarantee is made.
The current `v*` tag workflow publishes to hosted infrastructure. Creating a release
tag is a deployment operation, not simply documentation. See [CHANGELOG.md](CHANGELOG.md)
for historical releases.

## Repository layout

- `backend/app/`: API routes, schemas, models, services and durable job workers.
- `backend/alembic/`, `backend/tests/`: migrations and verification.
- `frontend/`: Streamlit pages, API client, tour and explanatory notes.
- `fine_tuning/`: labeling, training, evaluation and model export experiments.
- `graph_seed/`: reference seeds and graph-building scripts.
- `scripts/`: data loading, derived-index population and operational helpers.

## Data and next work

Historical records come from the
[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).
Source redactions and output pattern matching do not guarantee the absence of
personal information. Keep demonstrations limited to public/synthetic inputs.

Priorities are access control, recoverable backups, explicit inference failures,
exact draft review, durable work processing and manual completion. Validate the
[proposed credit-reporting reviewer workflow](docs/product_scope.md) before adding
more infrastructure or claiming business impact.
