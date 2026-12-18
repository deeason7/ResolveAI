"""
Populate the Neo4j knowledge graph from curated JSON + mined Postgres data.

Two sources, as designed in Phase 3:
  - CURATED (this directory's JSON): Regulation and ResolutionPattern nodes —
    domain knowledge the complaint data doesn't contain.
  - MINED (Postgres complaints table): Product, Issue, and Company nodes plus
    the edges between them — aggregated from the selected corpus.

Build order matters (edges need both endpoints to exist first):
  1. constraints (uniqueness on node keys → MERGE is fast and safe)
  2. products + issues + HAS_ISSUE         (mined taxonomy)
  3. regulations + APPLIES_TO + GOVERNED_BY (curated, linked into taxonomy)
  4. resolution patterns + ADDRESSES        (curated, linked to issues)
  5. companies + HAS_COMPLAINTS_ABOUT + RESOLVED_WITH (mined, top-N by volume)

Incremental seeding updates present relationships without pruning old ones.
For a dedicated public corpus set GRAPH_MODE=snapshot on both seed and worker.
Run PYTHONPATH=/app python /graph_seed/seed_graph.py --limit 500 in the API
container. See docs/jobs.md for the explicit snapshot replacement procedure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

# Bootstrap: make `app.*` importable whether run from repo root or the container.
_BACKEND = Path("/app")
if _BACKEND.exists() and str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
else:
    _local = Path(__file__).resolve().parent.parent / "backend"
    if _local.exists():
        sys.path.insert(0, str(_local))

from neo4j import AsyncGraphDatabase  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import AsyncSessionLocal  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("seed_graph")

_HERE = Path(__file__).resolve().parent

# --- Tunables (the risk model lives here on purpose — easy to recalibrate) ---

TOP_COMPANIES_DEFAULT = 500
NEO4J_BATCH = 1000

# Which company_response values count as a negative signal for risk. "Closed
# with explanation" is deliberately NOT here — it's the dominant outcome and
# means "no relief but answered", which would saturate the score if treated as
# adverse. We count only genuinely bad outcomes.
ADVERSE_RESPONSES = {"Untimely response", "Closed without relief"}

# risk_score = w_volume * (log-scaled volume) + w_adverse * (adverse rate).
# Both halves are in [0,1]; weights sum to 1. Tune freely — it's a prior, not
# a measured truth (Phase 6 can replace it with an outcome-derived score).
RISK_VOLUME_WEIGHT = 0.5
RISK_ADVERSE_WEIGHT = 0.5


# ---------------- Pure helpers (unit-tested) ----------------


def compute_risk_score(total: int, adverse: int, max_total: int) -> float:
    """Blend complaint volume (log-scaled) with the adverse-response rate.

    Log-scaling volume keeps a company with 50K complaints from being 1000x
    riskier than one with 50 — risk grows with magnitude, not raw count.
    """
    if total <= 0:
        return 0.0
    volume_factor = math.log10(total + 1) / math.log10(max_total + 1) if max_total > 1 else 0.0
    adverse_rate = adverse / total
    score = RISK_VOLUME_WEIGHT * volume_factor + RISK_ADVERSE_WEIGHT * adverse_rate
    return round(min(1.0, max(0.0, score)), 4)


def match_products_to_regulation(applies_to: list[str], product_names: list[str]) -> list[str]:
    """Fuzzy-link a regulation's product families to real mined product names.

    Substring match both directions so "Credit reporting" connects to the full
    CFPB string "Credit reporting, credit repair services, ...".
    """
    fams = [f.lower() for f in applies_to]
    out = []
    for prod in product_names:
        pl = prod.lower()
        if any(fam in pl or pl in fam for fam in fams):
            out.append(prod)
    return out


def match_issues_to_pattern(addresses: list[str], issue_names: list[str]) -> list[str]:
    """Keyword-link a resolution pattern to issues whose name contains a keyword."""
    if not addresses:
        return []
    kws = [k.lower() for k in addresses]
    return [iss for iss in issue_names if any(kw in iss.lower() for kw in kws)]


def build_response_to_pattern(patterns: list[dict]) -> dict[str, str]:
    """Map each raw company_response string to its ResolutionPattern id."""
    mapping: dict[str, str] = {}
    for p in patterns:
        for rv in p.get("response_values", []):
            mapping[rv] = p["id"]
    return mapping


def _load_json(name: str) -> list[dict]:
    with (_HERE / name).open() as f:
        return json.load(f)


# ---------------- Neo4j write helper ----------------


async def _unwind(session, query: str, rows: list[dict | str], batch: int = NEO4J_BATCH) -> int:
    """Send bounded batches within the caller's transaction."""
    written = 0
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        result = await session.run(query, rows=chunk)
        await result.consume()
        written += len(chunk)
    return written


# ---------------- Postgres mining ----------------


async def mine_postgres(top_n: int) -> dict:
    """Pull every aggregate the graph needs in one Postgres session."""
    async with AsyncSessionLocal() as s:
        await s.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        scope = "SELECT * FROM complaints"
        if settings.graph_mode == "snapshot":
            scope += " WHERE NULLIF(btrim(cfpb_complaint_id), '') IS NOT NULL"

        def corpus_sql(query: str):
            return text(f"WITH corpus AS ({scope}) " + query)

        products = [
            r["product"]
            for r in (
                await s.execute(
                    corpus_sql("SELECT DISTINCT product FROM corpus WHERE product IS NOT NULL")
                )
            ).mappings()
        ]
        issues = [
            r["issue"]
            for r in (
                await s.execute(
                    corpus_sql("SELECT DISTINCT issue FROM corpus WHERE issue IS NOT NULL")
                )
            ).mappings()
        ]
        product_issue = [
            dict(r)
            for r in (
                await s.execute(
                    corpus_sql(
                        "SELECT product, issue, count(*) AS freq FROM corpus "
                        "WHERE product IS NOT NULL AND issue IS NOT NULL "
                        "GROUP BY product, issue"
                    )
                )
            ).mappings()
        ]
        companies = [
            dict(r)
            for r in (
                await s.execute(
                    corpus_sql(
                        "SELECT company, count(*) AS total, "
                        "  sum(CASE WHEN company_response = ANY(:adverse) THEN 1 ELSE 0 END) "
                        "    AS adverse "
                        "FROM corpus WHERE company IS NOT NULL "
                        "GROUP BY company ORDER BY total DESC, company ASC LIMIT :limit"
                    ),
                    {"adverse": list(ADVERSE_RESPONSES), "limit": top_n},
                )
            ).mappings()
        ]
        top_names = [c["company"] for c in companies]
        company_product = []
        company_response = []
        if top_names:
            company_product = [
                dict(r)
                for r in (
                    await s.execute(
                        corpus_sql(
                            "SELECT company, product, count(*) AS cnt FROM corpus "
                            "WHERE company = ANY(:names) AND product IS NOT NULL "
                            "GROUP BY company, product"
                        ),
                        {"names": top_names},
                    )
                ).mappings()
            ]
            company_response = [
                dict(r)
                for r in (
                    await s.execute(
                        corpus_sql(
                            "SELECT company, company_response, count(*) AS cnt FROM corpus "
                            "WHERE company = ANY(:names) AND company_response IS NOT NULL "
                            "GROUP BY company, company_response"
                        ),
                        {"names": top_names},
                    )
                ).mappings()
            ]

    return {
        "products": products,
        "issues": issues,
        "product_issue": product_issue,
        "companies": companies,
        "company_product": company_product,
        "company_response": company_response,
    }


# ---------------- Orchestration ----------------


async def _write_graph(session, data, regulations, patterns) -> None:
    # 2. taxonomy (mined)
    await _unwind(
        session,
        "UNWIND $rows AS name MERGE (p:Product {name: name})",
        data["products"],
    )
    await _unwind(
        session,
        "UNWIND $rows AS name MERGE (i:Issue {name: name})",
        data["issues"],
    )
    await _unwind(
        session,
        "UNWIND $rows AS row "
        "MATCH (p:Product {name: row.product}) MATCH (i:Issue {name: row.issue}) "
        "MERGE (p)-[h:HAS_ISSUE]->(i) SET h.frequency = row.freq",
        data["product_issue"],
    )

    # 3. regulations (curated) + edges into taxonomy
    await _unwind(
        session,
        "UNWIND $rows AS row MERGE (r:Regulation {id: row.id}) "
        "SET r.title = row.title, r.cfr_reference = row.cfr_reference, "
        "    r.implementing_regulation = row.implementing_regulation, "
        "    r.summary = row.summary, r.key_provisions = row.key_provisions",
        regulations,
    )
    applies_to = [
        {"reg_id": reg["id"], "product": prod}
        for reg in regulations
        for prod in match_products_to_regulation(reg["applies_to"], data["products"])
    ]
    await _unwind(
        session,
        "UNWIND $rows AS row MATCH (r:Regulation {id: row.reg_id}) "
        "MATCH (p:Product {name: row.product}) MERGE (r)-[:APPLIES_TO]->(p)",
        applies_to,
    )
    # GOVERNED_BY derived transitively: reg APPLIES_TO product HAS_ISSUE issue
    await session.run(
        "MATCH (r:Regulation)-[:APPLIES_TO]->(:Product)-[:HAS_ISSUE]->(i:Issue) "
        "MERGE (i)-[:GOVERNED_BY]->(r)"
    )

    # 4. resolution patterns (curated) + ADDRESSES
    await _unwind(
        session,
        "UNWIND $rows AS row MERGE (rp:ResolutionPattern {id: row.id}) "
        "SET rp.pattern_type = row.pattern_type, rp.description = row.description, "
        "    rp.success_rate = row.success_rate",
        patterns,
    )
    addresses = [
        {"pattern_id": p["id"], "issue": iss}
        for p in patterns
        for iss in match_issues_to_pattern(p.get("addresses", []), data["issues"])
    ]
    await _unwind(
        session,
        "UNWIND $rows AS row MATCH (rp:ResolutionPattern {id: row.pattern_id}) "
        "MATCH (i:Issue {name: row.issue}) MERGE (rp)-[:ADDRESSES]->(i)",
        addresses,
    )

    # 5. companies (mined) + edges
    max_total = data["companies"][0]["total"] if data["companies"] else 0
    company_rows = [
        {
            "name": c["company"],
            "total": int(c["total"]),
            "risk_score": compute_risk_score(
                int(c["total"]), int(c["adverse"] or 0), int(max_total)
            ),
        }
        for c in data["companies"]
    ]
    await _unwind(
        session,
        "UNWIND $rows AS row MERGE (c:Company {name: row.name}) "
        "SET c.total_complaints = row.total, c.risk_score = row.risk_score",
        company_rows,
    )
    await _unwind(
        session,
        "UNWIND $rows AS row MATCH (c:Company {name: row.company}) "
        "MATCH (p:Product {name: row.product}) "
        "MERGE (c)-[h:HAS_COMPLAINTS_ABOUT]->(p) SET h.count = row.cnt",
        [
            {"company": r["company"], "product": r["product"], "cnt": int(r["cnt"])}
            for r in data["company_product"]
        ],
    )
    resp_to_pattern = build_response_to_pattern(patterns)
    resolved_with = [
        {
            "company": r["company"],
            "pattern_id": resp_to_pattern[r["company_response"]],
            "cnt": int(r["cnt"]),
        }
        for r in data["company_response"]
        if r["company_response"] in resp_to_pattern
    ]
    await _unwind(
        session,
        "UNWIND $rows AS row MATCH (c:Company {name: row.company}) "
        "MATCH (rp:ResolutionPattern {id: row.pattern_id}) "
        "MERGE (c)-[res:RESOLVED_WITH]->(rp) SET res.count = row.cnt",
        resolved_with,
    )


async def _prepare_snapshot(tx, replace: bool) -> None:
    """Only replace a dedicated, previously marked snapshot. Never adopt legacy data."""
    result = await tx.run(
        "MATCH (n) RETURN count(n) AS nodes, count(n.resolveai_snapshot) AS owned, "
        "count(DISTINCT n.resolveai_snapshot) AS generations, "
        "count(CASE WHEN n:ResolveAISnapshot AND n.scope = 'cfpb' THEN 1 END) AS markers"
    )
    state = await result.single()
    if not replace:
        if state["nodes"]:
            raise ValueError("Initial snapshot requires an empty graph")
        return
    if state["markers"] != 1 or state["nodes"] != state["owned"]:
        raise ValueError("Replacement requires a dedicated ResolveAI snapshot")
    if state["generations"] != 1:
        raise ValueError("Mixed snapshot generations")
    result = await tx.run(
        "MATCH (n)-[r]->() WHERE r.resolveai_snapshot IS NULL "
        "OR r.resolveai_snapshot <> n.resolveai_snapshot RETURN r LIMIT 1"
    )
    if await result.single():
        raise ValueError("Unexpected relationship in snapshot")
    await tx.run("MATCH ()-[r]->() WHERE r.resolveai_snapshot IS NOT NULL DELETE r")
    await tx.run("MATCH (n) WHERE n.resolveai_snapshot IS NOT NULL DELETE n")


async def seed(top_n: int, reset: bool, replace_snapshot: bool = False) -> None:
    snapshot = settings.graph_mode == "snapshot"
    if top_n < 1 or (snapshot and reset) or (replace_snapshot and not snapshot):
        raise ValueError("Invalid limit or incompatible graph mode and replacement flags")
    regulations = _load_json("regulations.json")
    patterns = _load_json("resolution_patterns.json")
    captured = datetime.now(UTC).isoformat()
    data = await mine_postgres(top_n)
    if snapshot and not data["companies"]:
        raise ValueError("No imported companies. Refusing to publish an empty snapshot")
    async with (
        AsyncGraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        ) as driver,
        driver.session(database=settings.neo4j_database) as session,
    ):
        if snapshot and not replace_snapshot:
            existing = await session.run("MATCH (n) RETURN 1 AS present LIMIT 1")
            if await existing.single():
                raise ValueError("Initial snapshot requires an empty graph")
        for constraint in _CONSTRAINTS:
            await (await session.run(constraint)).consume()
        if snapshot:
            await (
                await session.run(
                    "CREATE CONSTRAINT snapshot_scope IF NOT EXISTS "
                    "FOR (m:ResolveAISnapshot) REQUIRE m.scope IS UNIQUE"
                )
            ).consume()
        async with await session.begin_transaction() as tx:
            if snapshot:
                await _prepare_snapshot(tx, replace_snapshot)
            else:
                if await (await tx.run("MATCH (m:ResolveAISnapshot) RETURN m LIMIT 1")).single():
                    raise ValueError("Refusing incremental seeding of a historical snapshot")
                if reset:
                    await tx.run("MATCH (n) DETACH DELETE n")
            await _write_graph(tx, data, regulations, patterns)
            if snapshot:
                await tx.run(
                    "CREATE (:ResolveAISnapshot {company_limit: $limit, scope: 'cfpb'})",
                    limit=top_n,
                )
                await tx.run("MATCH (n) SET n.resolveai_snapshot = $stamp", stamp=captured)
                await tx.run("MATCH ()-[r]->() SET r.resolveai_snapshot = $stamp", stamp=captured)
            counts = await _summarize(tx)
            await tx.commit()
        log.info("Graph seed completed. Scope=%s counts=%s", settings.graph_mode, counts)


async def _summarize(session) -> dict:
    """Count nodes per label + total relationships for the closing log line."""
    out = {}
    for label in ("Company", "Product", "Issue", "Regulation", "ResolutionPattern"):
        res = await session.run(f"MATCH (n:{label}) RETURN count(n) AS n")
        out[label] = (await res.single())["n"]
    res = await session.run("MATCH ()-[r]->() RETURN count(r) AS n")
    out["relationships"] = (await res.single())["n"]
    return out


_CONSTRAINTS = [
    "CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT product_name IF NOT EXISTS FOR (p:Product) REQUIRE p.name IS UNIQUE",
    "CREATE CONSTRAINT issue_name IF NOT EXISTS FOR (i:Issue) REQUIRE i.name IS UNIQUE",
    "CREATE CONSTRAINT regulation_id IF NOT EXISTS FOR (r:Regulation) REQUIRE r.id IS UNIQUE",
    "CREATE CONSTRAINT pattern_id IF NOT EXISTS FOR (rp:ResolutionPattern) REQUIRE rp.id IS UNIQUE",
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Seed the Neo4j knowledge graph.")
    p.add_argument(
        "--limit",
        type=int,
        default=TOP_COMPANIES_DEFAULT,
        help=f"Top-N companies by volume to load (default {TOP_COMPANIES_DEFAULT}).",
    )
    p.add_argument("--reset", action="store_true", help="Wipe the graph before seeding.")
    p.add_argument(
        "--replace-snapshot", action="store_true", help="Replace a dedicated public snapshot"
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    asyncio.run(seed(top_n=args.limit, reset=args.reset, replace_snapshot=args.replace_snapshot))


if __name__ == "__main__":
    main()
