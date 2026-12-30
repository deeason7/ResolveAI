"""Dated, offline reference excerpts. Selection does not establish legal applicability."""

from datetime import date

from app.schemas.agent import DraftCitation, RegulationResult

# Verify the literal excerpt against the cited edition before changing a record.
# A new edition needs a new version. Older drafts carry their own snapshots.
CREDIT_REPORT = RegulationResult(
    citation=DraftCitation(
        source_id="15-USC-1681i-a-1-A",
        version="2023",
        label="15 U.S.C. § 1681i(a)(1)(A) (2023 edition)",
        excerpt="conduct a reasonable reinvestigation to determine whether the disputed information is inaccurate",
    ),
    scope="Disputed credit file information. Consult the full section for conditions and exceptions.",
    url="https://www.govinfo.gov/content/pkg/USCODE-2023-title15/html/USCODE-2023-title15-chap41-subchapIII-sec1681i.htm",
    text_checked_on=date(2026, 12, 29),
)
CARD_BILLING = RegulationResult(
    citation=DraftCitation(
        source_id="15-USC-1666-a-2",
        version="2023",
        label="15 U.S.C. § 1666(a)(2) (2023 edition)",
        excerpt="indicates the obligor's belief that the statement contains a billing error",
    ),
    scope="Written notices about credit billing errors. Consult the full section for conditions and exceptions.",
    url="https://www.govinfo.gov/content/pkg/USCODE-2023-title15/html/USCODE-2023-title15-chap41-subchapI-partD-sec1666.htm",
    text_checked_on=date(2026, 12, 29),
)

# Keep this narrower than the graph's keyword links. Mixed product groups
# and unrecognized IDs get no source until they have been reviewed.
_BY_PRODUCT = {
    "credit reporting": ("FCRA", CREDIT_REPORT),
    "credit card": ("TILA", CARD_BILLING),
}


def select_references(product: str, graph_ids: set[str]) -> list[RegulationResult]:
    candidate = _BY_PRODUCT.get(product.strip().casefold())
    if candidate is None or candidate[0] not in graph_ids:
        return []
    return [candidate[1]]
