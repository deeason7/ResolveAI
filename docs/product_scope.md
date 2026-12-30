# Product scope and evidence

Reviewed 2026-12-30. This is a prototype for complaint triage and response review,
not a system that establishes whether a consumer's underlying problem was solved.

## Initial user hypothesis

The proposed first user is a reviewer on a small team handling credit-reporting
disputes. The working hypothesis is that one queue, relevant case context, and a
reviewable draft reduce the effort of preparing a response. No interviews or
observed customer workflow establish that hypothesis yet. Validate it with relevant
reviewers before expanding the product; proxy-user feedback is a separate signal.

The existing software accepts several financial product categories. Narrowing the
initial demonstration to credit reporting is a product choice for evaluation, not
an implemented restriction on intake.

## Data and outcome boundaries

- Demonstrations use public historical CFPB records and clearly synthetic cases.
  Do not enter account numbers, contact details, or private customer documents.
- A public complaint is an allegation. A historical company response category is
  not a verified account of remediation, and a retrieved neighbor is not a legal
  precedent or proof that a proposed response will work.
- Imported, classified, drafted, approved, delivered, and resolved are different
  counts. New approvals use `response_approved`; legacy `resolved` cases retain
  unknown outcome markers. Neither establishes delivery, consumer satisfaction,
  or correction of a credit report.
- Drafts require a reviewer to check facts, cited sources, and commitments. Current
  pattern checks and tone scores do not certify legal accuracy or compliance.
- Hosted configuration skips local inference. Cloud calls can contain complaint
  text and retrieved context; output pattern redaction does not anonymize requests.

## One synthetic workflow to evaluate

**Case:** Alex Example disputes a fictional account on a credit report. The
complaint names Example Credit Bureau and contains no real identifying details.

1. A staff user submits the synthetic narrative in **Intake** and opens the saved
   case.
2. A reviewer opens **Triage Queue**. During processing, the case appears
   under **In progress**. If classification fails, **Blocked** shows the reason.
   The reviewer opens the case and records a manual classification against
   the original text. Reports with CFPB IDs remain in **Public reports**.
   Check the origin of older records marked **Source unconfirmed**.
3. The reviewer checks available evidence and saves a staff-authored response
   that proposes investigation. The reviewer can also revise a generated draft.
4. Another staff member opens **Ready for staff**, reads the latest saved
   text, compares revisions if needed and approves that version. A draft
   written for earlier inputs needs a new revision. Export produces the
   approved text and records the action.
5. A staff reviewer records simulated delivery. When the exercise ends, they
   close the case with an explicit outcome and reason.

Measure task completion, time to a reviewed response, correction count, and whether
reviewers can identify stale or unavailable evidence. Record participants, dataset,
revision, failures, and comparison workflow. No time savings or resolution-rate
improvement has been established by this scope document.
