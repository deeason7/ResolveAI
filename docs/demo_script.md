# Demo script

Demonstrate observable behavior with public records and synthetic intake. Explain
what a screen proves and where the implementation still needs work. See
[product scope](product_scope.md) for the initial reviewer hypothesis.

## Pre-flight

Use a disposable local environment for write demonstrations. Follow the
[local setup](../README.md#local-setup) and provision separate
[staff and viewer accounts](access.md). Verify that the API rejects viewer
writes.

```bash
docker compose up -d
docker compose ps api frontend classification-worker resolution-worker index-worker
```

Compose starts the three PostgreSQL workers as services. Check the dashboard
at `http://localhost:8511` and API docs at `http://localhost:8010/api/docs`.
Verify the configured inference provider and use synthetic data for model calls.

## Read-only walkthrough

Open the site signed out and select **Launch the demo** to start the guided tour.

1. **Dashboard:** show the loaded record count and date range. Imported records
   are not evidence of classification, drafted responses, or resolved cases.
2. **Triage:** inspect ordering, filters, unscored cases, and an original narrative.
   Compare the proposed priority with the actual text rather than asserting it is
   correct because a model assigned it.
3. **Complaint detail:** show similar public complaints and their response
   categories. These are context, not verified successful resolutions.
4. **Analytics and graph:** explain that company scores and reference links are
   derived signals; do not present them as legal or causal findings.
5. **Observatory:** inspect logged calls and their provider. Explain incomplete
   failure/cost coverage before interpreting a total.

Verify the serving revision and viewer access before using the hosted app.
See [managed deployment checks](deployment-free.md#5-verify-end-to-end).

## Synthetic staff workflow

For a provider-free rehearsal, set `LLM_SKIP_LOCAL=true` and leave the cloud
inference keys empty in the disposable environment before starting the services.
Use the [staff API](api_reference.md) for this exercise. Submit the example through `POST /api/v1/complaints/` using a
staff bearer token.

```json
{
  "narrative": "This is a synthetic demonstration. Alex Example found an unfamiliar account on a credit report and asks Example Credit Bureau to investigate. The example includes no real account number or identifying documents.",
  "product": "Credit reporting, credit repair services, or other personal consumer reports",
  "issue": "Incorrect information on your report",
  "company": "Example Credit Bureau",
  "state": "GA"
}
```

Record the case ID, then:

1. Watch the case enter the queue. Report observed completion and latency; do not
   promise a classification or a fixed response time in advance.
2. Read the narrative and inspect the classification outcome. Without a provider,
   use the classification override endpoint to record the classification and reason.
3. Save a staff-authored response with a reason. An edit creates a new saved
   revision. If you demonstrate a generated draft, inspect its evidence and checks
   before revising or requesting regeneration of unsupported text.
4. Read the exact saved revision before approving it. Staff-authored text requires
   confirmation that it was reviewed without automated checks. If the draft or
   case version changes during review, reload and read the current saved text.
5. Export the approved response and compare the download with the saved text.
   Record simulated delivery, then close the case with an explicit outcome and
   reason. The simulation sends no message. Legacy `resolved` cases retain unknown
   outcomes, and this exercise provides no evidence of actual customer remediation.

## Failure demonstration and cleanup

Use controlled local provider stubs and isolated data for failure scenarios.
Show the job's progress or recorded failure in Workspace. The
[durable job runbook](jobs.md#ownership-and-retries) describes retry limits,
worker leases and the possibility of repeat provider calls.

Keep synthetic case IDs with the demo notes. Do not delete rows by a broad company
name selector or approve a draft merely to tidy a demo. Reset only an explicitly
disposable environment after confirming that no real work is stored there.
