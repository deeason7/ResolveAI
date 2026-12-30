# Running tests

Run these commands from `backend/` with uv 0.13.7 and Python 3.11 available.

```sh
uv sync --locked --extra dev --python 3.11
uv run --no-sync pytest tests/ -q
uv run --no-sync ruff check . ../frontend ../scripts
uv run --no-sync ruff format --check . ../frontend ../scripts
```

The default suite uses a temporary SQLite file with foreign keys enabled and
in-process service fakes. PostgreSQL tests are skipped unless `--run-postgres`
is supplied. No database service is needed for the default run. SQLite and mocks
do not establish PostgreSQL migration or transaction behavior.

When dependency inputs change, run these commands from the repository root and
review the resulting lockfile diffs with the input changes.

```sh
uv lock --project backend --python 3.11
uv lock --check --project backend --python 3.11
uv pip compile --quiet --universal --python-version 3.11 --generate-hashes \
  --no-annotate --no-header --output-file frontend/requirements.txt frontend/requirements.in
```

The backend images run `uv sync --locked`. The Space adds the `space` extra.
The [one-off labeling target](deployment.md#local-access-and-labeling) adds
the Bedrock SDK. The test environment includes that extra. Training and
model conversion use a separate environment.

Both dashboard images use a clean Python 3.11 environment, prebuilt wheels
and the hashes in `frontend/requirements.txt`. CI regenerates this file
and checks the diff. Streamlit Community Cloud also reads the
[dashboard requirements](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

### Updating release inputs

- Change a direct requirement in its input file. To update a transitive
  package deliberately, add `--upgrade-package NAME` to the relevant lock
  command. Review added and removed dependencies, supported Python versions,
  licenses and published advisories before running the suites.
- Run `uv audit --project backend --locked` for the backend. This
  [preview command](https://docs.astral.sh/uv/reference/cli/#uv-audit)
  queries an external advisory service. Check the dashboard pins separately.
  Record the lookup date, affected versions and any open findings. A match
  identifies a dependency that needs review.
- For a Python or uv image update, inspect the upstream multi-platform
  manifest with `docker buildx imagetools inspect IMAGE:TAG`. Verify Linux
  amd64 and arm64 support, then update the [index digest](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions)
  in all three Dockerfiles. Keep the uv version in CI in sync. OS packages
  installed during the build can still change.
- Verify the release commit in the upstream repository before updating an
  [action reference](https://docs.github.com/en/actions/reference/security/secure-use#using-third-party-actions)
  or a Ruff hook. Pin the full commit and keep the release comment current.
  For Ruff, update the development requirement, the backend lock and the
  hook together. Check the changed files with both hooks in a clean checkout.
- Rebuild the API, labeling, dashboard and Space images. Run the database
  suite, offline dashboard tests and Space drill below. A change to the
  embedding stack also needs a comparison with the same model and sample
  inputs before reusing an existing vector index.

## Disposable PostgreSQL

The integration suite supports PostgreSQL 16; CI uses `postgres:16.3-alpine`,
matching the current Compose image. It does not run the application Compose
stack or load a deployment environment file. For an isolated local container:

```sh
docker run --name resolveai-test-postgres --rm -d \
  -e POSTGRES_DB=resolveai_test_local \
  -e POSTGRES_USER=resolveai_test \
  -e POSTGRES_PASSWORD=test-only-password \
  -p 127.0.0.1:55432:5432 postgres:16.3-alpine
docker exec resolveai-test-postgres pg_isready -U resolveai_test -d resolveai_test_local
```

Wait for `pg_isready` to report that it is accepting connections, then run:

```sh
TEST_DATABASE_URL='postgresql+asyncpg://resolveai_test:test-only-password@127.0.0.1:55432/resolveai_test_local' \
TEST_DATABASE_ALLOW_RESET=yes \
uv run --no-sync pytest tests/integration/ --run-postgres -m postgres -q
```

Every integration test **drops and recreates the entire public schema** in its
configured database. Use a dedicated disposable database containing no useful
data, and run one integration process per database. Parallel processes must use
different database names; the fixture does not support sharing a target.

The guard requires all of the following before resetting data:

- Explicit `TEST_DATABASE_URL`; the application's `DATABASE_URL` is never used.
- `TEST_DATABASE_ALLOW_RESET=yes` and the `--run-postgres` option.
- The `postgresql+asyncpg` driver, a loopback host, an explicit user and no URL
  query parameters that could override connection settings.
- A database named `resolveai_test` or `resolveai_test_<lowercase_suffix>`.
- A connected `current_database()` matching that validated name.

These checks prevent common targeting mistakes, not deliberate misuse. Do not
forward a production database to a local port or rename valuable data to fit
the test naming convention. The suite never creates or drops a database, but
its schema reset destroys all objects in the disposable database's public schema.

Each `pg_engine` fixture builds schema through Alembic from empty. The
`postgres_database` fixture also exposes `upgrade(revision)` for migration
tests. The migration subprocess uses the test URL, synthetic configuration,
and a temporary working directory without a `.env` file. Its connection is
separate from the unit suite's SQLite application singleton. Use `pg_engine`
or `pg_sessionmaker` explicitly in PostgreSQL tests and mark them `postgres`.

Coverage includes an empty migration chain, a linked-data upgrade from a previous
revision, foreign-key and unique-constraint rejection, two independent database
connections racing at a synchronization barrier, and visibility before/after
commit. The migration tests check raw SQL viewer defaults and legacy classification
provenance. Classification tests persist real outage state and synchronize a human
commit during inference; recovery includes the new metadata. The uniqueness race
establishes the database backstop; it does not claim
that every API currently handles that conflict correctly.

The staff queue tests read from a second connection during an uncommitted
edit and follow the saved response through review, delivery and closure.
The import tests replay the default 10,000-row API batch and check stored
IDs, date handling, duplicate counts and separation from staff work.

Stop only the disposable container created above when finished:

```sh
docker stop resolveai-test-postgres
```

CI runs integration tests as a separate job in the reusable workflow.
Local success does not establish hosted CI success or branch-protection settings.

## Synthetic retrieval check

From the repository root, point the locked backend interpreter at a trusted
local `sentence-transformers/all-MiniLM-L6-v2` snapshot. The recorded snapshot
was `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The script checks the model
weight digest and loads the local files on CPU without a service connection.

```sh
HF_HUB_OFFLINE=1 backend/.venv/bin/python -I scripts/check_retrieval.py "$MODEL_DIR"
```

Each query with a match has two synthetic examples. Two queries in each set
have none. The table shows topic matches divided by returned reports, with
up to five results per query. The keyword baseline uses token Jaccard similarity
with positive overlap. The vectors use cosine similarity.

| Set | Queries | Reports | Keyword | Vector | Vector at 0.65 |
|---|---:|---:|---:|---:|---:|
| Credit reporting | 12 | 20 | 12/60 | 19/60 | 14/20 |
| Card and bank accounts | 8 | 12 | 11/33 | 12/40 | 10/10 |

On the first set, 0.65 was the lowest tested threshold that kept a correct
result while suppressing both unmatched queries. It missed six relevant
reports. No tested threshold reached the exploratory 80% precision target
there. The second set missed two relevant reports at that floor. The same
author wrote these short prompts and assigned the topics. Independent review
and a representative corpus are still needed. This comparison excludes
database filters, approximate search and response quality.

## Dashboard startup

From the repository root, run the same Streamlit entry tests as CI using
the locked dashboard dependencies. The tests mount separately from the image.

```sh
docker build -t resolveai-entry-test frontend
docker run --rm --network none -v "$PWD/frontend/tests:/app/tests:ro" resolveai-entry-test python -m unittest discover -s tests -v
```

Streamlit AppTest uses simulated HTTP responses and a virtual clock to check
a delayed wake, persistent outage, explicit retry, unsupported API version,
malformed access settings and ambiguous login timeout. It also renders the
dashboard charts and graph, changes the graph center and follows a staff
logout into a viewer session. The detail page must open empty without
requesting the previous case. Other page tests exercise a renamed graph node,
source display, skipped checks, unavailable judging, stale review and an older
API without a verified similarity scope. Queue tests cover the general viewer
response, a server that ignores the work filter, page reset, visible reasons
and an empty ready queue with blocked work. The tour tests open each step
on its page during an API outage, including Workspace and the final step.
Refresh tests check the selected filter and verify that reloading one company
limit leaves another cached.

For a browser check, use two disposable staff accounts and synthetic data.
Save a manual response while inference is unavailable, sign out, open the
case from the second account's queue and approve the exact saved revision.
Verify that recording delivery changes the next action and that only closure
moves it to Completed. Also finish the demo tour as a viewer. Check both
dashboard release orders. An older server may ignore `work_view` and return
the general queue. The dashboard must warn the reviewer in that case.
During a similarity timeout, the reviewer should still have access to the
editor. A rerun should wait for **Refresh matches** before retrying the same
failed lookup. An access denial must still stop the page.

## Deployment verification

The reusable [CI workflow](../.github/workflows/ci.yml) covers lint, unit and
PostgreSQL tests, Compose builds for `api`, `labeling` and `frontend`, and the
root Space image build. [Image checks](../scripts/check_image_contents.py)
run offline as the runtime user. They inspect copied files, import the
installed libraries, check for misplaced tools and compare each dashboard
environment with its platform-specific lock entries.
The Space job checks the packaged revision and starts the real
supervisor on an internal Docker network with disposable PostgreSQL and Redis.

From the repository root with a clean checkout and current `origin/main`:

```sh
docker build --build-arg BUILD_REVISION="$(git rev-parse HEAD)" -t resolveai-space:ci .
bash scripts/check_space_runtime.sh resolveai-space:ci origin/main
```

The gateway checks cover the root HTML, Streamlit health, WebSocket upgrade,
API routing and rejection of a root POST. Verify a real browser separately
using the [cold-start procedure](deployment-free.md#cold-starts-and-stalled-jobs).

The fixture provisions a viewer and an analyst with public registration
disabled. The incumbent and candidate clients both check that registration
returns HTTP 403. They sign in as the viewer, try a denied complaint
submission, refresh the session and sign out. The second client comes
directly from the Space image. Its logout must also clear the selected case.

The [staff check](../scripts/check_space_workflow.py) holds a case lock
while the worker claims a new complaint. It stops the worker mid-job,
waits for its replacement to reclaim the lease and checks that the first
lease cannot authorize a write. With model providers disabled, the analyst
can triage manually, save two revisions, approve the second, export the
exact reviewed bytes, simulate delivery and close the case.

The fixture stops and restarts Redis and PostgreSQL separately. Liveness
must stay up during each outage. Readiness must identify the unavailable
store and recover within a 45-second budget for each transition. Requests
and retries share that budget. The test reads the case, drafts, decision,
audit trail and job back from PostgreSQL after both restarts. The complete
image job has a 20-minute limit.

This check runs HTTP in development mode with Streamlit session state stubbed.
It does not verify production HTTPS cookies, a real hosting network, browser
rendering or the provider's idle wake behavior. Use the actual incumbent client
revision as the second argument when the dashboard differs from main.

Use [managed end-to-end checks](deployment-free.md#5-verify-end-to-end) or
[VM session checks](deployment.md#verify-session-transport-before-release)
against the reviewed release. Record the deployed commit, schema revision,
live browser sign-in and refresh results, and job completion for a synthetic
case. Check hosted runtime diagnostics independently when a startup or worker
transition fails.

## Dependency compatibility

The application currently pins SQLModel 0.0.38 and the verified FastAPI 0.136.3 /
SlowAPI 0.1.9 pairing. A fresh CI install on 2026-10-21 selected SQLModel 0.0.48
and failed existing UTC-naive timestamp writes. SQLModel's
[0.0.45 release notes](https://sqlmodel.tiangolo.com/release-notes/#0045-2026-09-21)
describe that breaking datetime change. A timezone migration needs coordinated
model, schema and backup checks; a dependency install must not implicitly change
that contract. The newer FastAPI router representation also bypassed SlowAPI's
default-limit discovery; the refresh outage regression test caught that failure.

The compatibility pins are part of the committed backend lock. Verify lock
freshness from the repository root with `uv lock --check --project backend`.
The dashboard lock has its own hash-checked regeneration step above.
