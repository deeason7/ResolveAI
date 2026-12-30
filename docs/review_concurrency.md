# Saved response review and concurrent processing

A decision identifies one persisted draft and the case version displayed with
it. The API briefly locks the case, checks the submitted identity and versions,
verifies that the draft is the latest eligible revision, then writes the state,
review event and audit entry in one transaction. Competing decisions produce
one success and one 409 instructing the reviewer to reload. Rejection permanently
invalidates that revision for approval, even if generation later fails.

`case_version` advances when successful classification, generation, review or a
saved draft changes the case. Failed attempts preserve the job's expected version
so a bounded retry can recover without inventing new input. `input_revision`
advances when a new classification or staff label is accepted. Manual response
saves and approvals change the case version while keeping the input revision. Draft
version numbers count saved responses, allocated while holding the case lock and
protected by a unique constraint.

The history and latest-draft endpoints read the case version, response and
decision together in one query. A read-only session can display the last
committed version while another staff member is approving a response. A
subsequent read sees that approval and the corresponding new case version.
Writers still lock the case and reject decisions about superseded drafts.

Durable jobs carry their own identity, expected case version and input revision.
Workers check eligibility before inference, end the read transaction during
external work, then lock the case and the owned job before persisting output.
An expired lease, obsolete input or completed job cannot reopen approved text or
replace a newer draft. Claims do not advance case versions. Classification-triggered
work remains `escalated` during inference; explicit requests use `agent_triggered`.

A rejection and its replacement job commit together. Repeating the same rejection
identity and feedback returns the original job; it does not repeat the review or
reopen a later approval. Reusing a request key with different content returns 409.
Duplicate external calls can still occur after lease expiry, but their persisted
business effects are fenced. See [durable jobs](jobs.md) for admission, bounded
attempts, staff retries and the migration boundary.

## Reviewer behavior

The UI retains the entire displayed saved draft and its case version across
reruns. An explicit reload replaces that snapshot. Buttons send its identity;
a 409 asks the reviewer to reload before trying again.

1. A staff reviewer opens the complaint and chooses **Write a response** or
   **Edit as new revision**. Saving records the staff author and reason with a
   new immutable revision. The previous revisions remain visible for comparison.
2. A reviewer reads the saved text and approves its version. For staff-authored
   text, the reviewer explicitly confirms the review with automated checks skipped.
   Automated drafts require passing checks. The editor hides approval while open.
3. A staff reviewer chooses **Prepare export** for the approved revision, then
   downloads the file. Preparation verifies the approval hash and records the
   actor, draft and approval IDs before returning the exact saved UTF-8 bytes.
   Verified source matches accompany the export audit record. For a cited draft,
   staff can download a separate JSON record containing its revision ID, version,
   response hash and dated excerpts.
4. In **Case outcome**, record simulated delivery with a reason. The case then
   awaits an outcome. Record `Remediated`, `No remediation`, or `Unknown` and a
   reason when closing it. Both actions are attributed to the signed-in staff
   reviewer and bound to the exact approved revision.

The same staff account can author and approve a response. The audit records the
actual actor for each action.

New approvals use `response_approved`. Simulated delivery and closure have their
own fields and audit events. Legacy `resolved` cases remain
unchanged and marked as legacy approval/outcome unknown. Migration assigns a
version baseline of 1 and marks existing drafts `legacy_provenance=true`; it does
not reconstruct historical input provenance or fabricate review events.

### Automated draft evidence

Structure, content patterns, source matching and tone are saved on each new
generated revision. Passing a source check only means the reference matches
a supplied snapshot and its dated label appears in the response. Consult the
full source independently. An absent citation can skip that check. A prior
failure skips tone, and an unavailable judge blocks automatic passage.

Older aggregate verdicts retain their original approval rules. Missing layer
results appear as unknown. A recorded failure or inconsistent evidence blocks
approval even when the aggregate says passed. Saving a staff edit starts a new
manual revision without carrying checks over to changed text.

## Deployment and recovery

This is a coordinated application/worker/client change. Prepare a complete
backup and verified recovery target. Stop old writers and consumers before
applying migrations through `a81c52e704bf`, then start the matching API, workers
and frontend. The migrations leave authorship and outcome fields empty for prior
rows and protect recorded authorship and outcomes from downgrade.
The new nullable JSONB field keeps earlier check evidence unknown. Old binaries
expect the preceding schema head and fail readiness after upgrade. Freeze
writes until a compatible forward build is verified. Reload clients before
review. Requests without a review identity fail closed.
No shared database migration or deployment is performed by the local test suite.

Inventory queued and in-flight work before enabling the PostgreSQL producers and
workers. The new binaries do not consume Redis streams. Existing stream messages
and stranded cases need a reviewed reconciliation/cutover; the additive migration
does not invent jobs for them. Do not reset approved or reviewable cases or replay
historical rejection feedback to make a queue drain. See [jobs](jobs.md).

PostgreSQL prevents updates to saved draft rows and updates/deletes to review
events. Reviewed drafts cannot be deleted. Corrections require a new revision.
Once reviews exist, downgrade refuses to delete that history; prefer a compatible
forward fix. Restoring an older backup requires its matching application/schema
in an isolated target before a forward upgrade.

## Verification

`backend/tests/integration/test_review_concurrency.py` uses independent PostgreSQL
sessions, barriers and events for competing decisions, duplicate generation,
concurrent result persistence and slow inference crossing an approval or input
change. It also checks raw SQL immutability and downgrade refusal. The backup
integration tests restore exact review relationships and text hashes. SQLite and
frontend contract tests cover stale/cross-case IDs, missing identities, rejection
invalidation and retained UI snapshots; they do not establish browser behavior.
