"""
Per-page "under the hood" notes for the sidebar.

The sidebar explains the implementation decisions and limits for each page.
The notes are collapsed by default and linked from the final guided-tour step.
"""

from __future__ import annotations

import streamlit as st

_STACK_FOOTER = (
    "Stack: FastAPI · PostgreSQL · Redis · Qdrant · Neo4j · Streamlit. "
    "Ollama is optional; production examples use cloud inference. These notes describe "
    "implementation choices and limits, not verified production readiness."
)

_NOTES = {
    "Dashboard": """
**Date windows.** Cards and the sentiment chart share daily counts. The default
reference date is the busiest day in the trend results. Select another date
to compare a different period.

**Coverage matters.** Unclassified volume remains visible. Imported records,
classified records, drafted responses and approved cases are different counts.
Sentiment describes a model/teacher label, not a verified customer outcome.
""",
    "Triage Queue": """
**Staff views.** One query reads the latest draft, review and matching jobs
before counting and paging. Failed indexing work leaves staff review available.
Public reports and cases with unknown legacy outcomes have separate views.
The general queue is available to viewers and can mix record types.

**Ordering.** Higher recorded priority and urgency come first. Cases without
scores sort last. Creation time and the case ID break ties.

**Priority is a suggestion.** Review the original complaint and unavailable/stale
classification evidence. There is no measured reviewer-time saving or recall
improvement attached to this queue yet.
""",
    "Complaint Detail": """
**Similar public reports.** Qdrant ranks candidate IDs. PostgreSQL supplies the
text and filters out the current case, submissions without a public source ID
and records from the same day or later. A response category cannot establish
what happened to the consumer.

**Limited checks.** Each automated draft records structure, content patterns,
dated source matches and tone separately. A skipped or unavailable check
has no passing result. Older drafts may lack this evidence. Reviewers still
need to verify claims, exceptions and current applicability.

**Exact saved-draft review.** Approval sends the displayed draft ID and case
version. A short case lock and immutable review event bind the decision to that
text. A stale submission requires reopening the saved text. Staff edits create
new revisions and require explicit review without automated checks. Export uses
the approved revision. Simulated delivery and case closure are separate actions.
""",
    "Analytics": """
**Complaint counts.** The table uses one PostgreSQL aggregate for the companies
shown. Urgency and sentiment describe the recorded labels. Assessing a company
would require additional evidence, including how many consumers it serves.
""",
    "Graph Explorer": """
**Bounded graph queries.** APOC supplies a neighborhood with a capped traversal
depth. pyvis renders that data inside a Streamlit HTML component; frontend behavior
still requires browser-level verification.

**Reference provenance matters.** Seeded company/product/issue/reference links are
context for review. A relationship does not prove legal applicability or a
successful remediation. Node titles and IDs must remain distinct when recentering.
""",
    "LLMOps Observatory": """
**Recorded usage, incomplete accounting.** Workers persist provider, model, tokens,
estimated cost and latency alongside some business writes. Failed attempts and
unknown pricing are not fully represented. A zero cost is not proof of a free call,
and the total is not the cost of operating or processing the whole corpus.

**Provider failure is distinct.** Provider `none` means no model answered;
`was_fallback` indicates a cloud response after local failure. Unavailable
classification records no new label; retained previous labels are marked stale.

**Scale needs measurement.** Some latency/violation endpoints load matching rows
into Python. A bounded response does not imply bounded query or memory use.
""",
    "Workspace": """
**Case and job counts.** The board reads complaint status and durable job
progress from PostgreSQL. Separate reads can see different points in time.
Response approval records the reviewed text and decision.

**Durable queue.** Case changes and job intent commit together. Workers claim
jobs with a lease and verify that it remains valid before saving results.
A retry can repeat an external provider call.

**Bounded submission.** A staff batch request has a size cap, but existing queued
work, retries and provider limits still determine completion time.
""",
}


def render(page_title: str) -> None:
    """Sidebar expander with the active page's engineering notes."""
    notes = _NOTES.get(page_title)
    if not notes:
        return
    with st.expander("🛠️ Under the hood", expanded=False):
        st.markdown(notes)
        st.caption(_STACK_FOOTER)
