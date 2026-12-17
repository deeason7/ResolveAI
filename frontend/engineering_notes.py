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
**Shared aggregate payload.** Cards and chart windows reuse daily buckets instead
of loading complaint narratives into the browser. Date windows anchor to the
newest complaint, which makes historical records visible.

**Coverage matters.** Unclassified volume remains visible. Imported records,
classified records, drafted responses and approved cases are different counts.
Sentiment describes a model/teacher label, not a verified customer outcome.
""",
    "Triage Queue": """
**Database ordering and pagination.** Filters and sorting run in SQL; rows carry
narrative previews and the detail endpoint loads the full text. Explicit
`NULLS LAST` keeps unscored rows from leading a descending PostgreSQL sort.

**Priority is a suggestion.** Review the original complaint and unavailable/stale
classification evidence. There is no measured reviewer-time saving or recall
improvement attached to this queue yet.
""",
    "Complaint Detail": """
**Similarity, not proven precedent.** Qdrant searches 384-dimensional embeddings;
the similar-complaint endpoint hydrates matches from PostgreSQL and excludes the
query case. Historical response categories do not prove successful remediation.
Retrieval relevance and latency need workload-specific evaluation.

**Limited checks.** Pattern matching, citation-title matching and a tone judge
provide signals. They do not establish factual/legal accuracy. The current UI can
show an unrun tone layer as passed; inspect actual recorded violations and context.

**Exact saved-draft review.** Approval sends the displayed draft ID and case
version. A short case lock and immutable review event bind the decision to that
text. A stale submission requires reopening the saved text. Staff edits create
new revisions and require explicit review without automated checks. Export uses
the approved revision. Simulated delivery and case closure are separate actions.
""",
    "Analytics": """
**Mixed sources.** SQL produces complaint aggregates; the company table supplements
them with Neo4j-derived scores and reference links. Missing graph data reduces
coverage. These heuristic scores are not independently validated risk estimates.

**Known growth limits.** The page makes serial graph calls for company profiles.
Measure query count and page latency before increasing the dataset or claiming
interactive performance at a particular scale.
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
