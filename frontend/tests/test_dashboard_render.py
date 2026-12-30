"""Render representative pages with the installed UI libraries and synthetic responses."""

import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import api_client

PAGES = Path(__file__).resolve().parents[1] / "pages"


class DashboardRenderTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(httpx.Client, "request", side_effect=AssertionError))
        self.enterContext(patch.object(api_client, "is_demo", return_value=False))

    def respond(self, method, **payload):
        return self.enterContext(patch.object(api_client, method, return_value=payload))

    def test_dashboard_renders_three_charts_and_recent_activity(self):
        self.respond(
            "sentiment_trends", points=[{"day": "2026-01-02", "sentiment": "neutral", "count": 2}]
        )
        self.respond(
            "products_breakdown",
            items=[{"product": "Cards", "total": 2, "urgency_counts": {"2": 2}}],
        )
        self.respond(
            "companies_risk",
            items=[
                {
                    "company": "Example",
                    "total_complaints": 2,
                    "avg_urgency": 2,
                    "urgent_count": 0,
                    "extreme_negative_count": 0,
                }
            ],
        )
        self.respond(
            "list_complaints",
            items=[
                {
                    "created_at": "2026-01-02T01:02:03",
                    "company": "Example",
                    "product": "Cards",
                    "status": "open",
                    "sentiment": "neutral",
                    "urgency": 2,
                }
            ],
        )

        page = AppTest.from_file(str(PAGES / "dashboard.py")).run(timeout=15)
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[0].value, "2")
        self.assertEqual(len(page.get("plotly_chart")), 3)
        self.assertEqual(page.dataframe[0].value["company"].tolist(), ["Example"])

    def test_graph_renders_an_edge_and_recenters_on_selection(self):
        explore = self.respond(
            "graph_explore",
            nodes=[
                {"id": "a", "labels": ["Product"], "props": {"name": "Cards"}},
                {"id": "b", "labels": ["Regulation"], "props": {"title": "Renamed reference"}},
            ],
            edges=[{"source": "a", "target": "b", "type": "HAS_ISSUE"}],
        )
        page = AppTest.from_file(str(PAGES / "graph_explorer.py")).run(timeout=15)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get("iframe")), 1)
        self.assertIn("HAS_ISSUE", page.get("iframe")[0].proto.srcdoc)
        page.selectbox[0].select("b").run()
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertFalse(page.warning)
        self.assertEqual(page.text_input[0].value, "b")
        explore.assert_called_with("b", depth=1)

    def test_analytics_uses_one_company_summary_without_graph_lookups(self):
        self.respond("sentiment_trends", points=[])
        self.respond("products_breakdown", items=[])
        reports = self.respond(
            "companies_risk",
            items=[
                {
                    "company": "Bank",
                    "total_complaints": 4,
                    "avg_urgency": 2,
                    "urgent_count": 0,
                    "extreme_negative_count": 1,
                }
            ],
        )
        graph = self.enterContext(
            patch.object(api_client, "company_profile", side_effect=AssertionError)
        )
        page = AppTest.from_file(str(PAGES / "analytics.py")).run(timeout=15)
        self.assertFalse(page.exception)
        reports.assert_called_once_with(limit=15)
        graph.assert_not_called()
        self.assertEqual(page.dataframe[0].value["company"].tolist(), ["Bank"])
        self.assertEqual(
            set(page.dataframe[0].value.columns),
            {
                "company",
                "total_complaints",
                "avg_urgency",
                "urgent_count",
                "extreme_negative_count",
            },
        )

    def test_older_graph_properties_are_absent_from_tooltips(self):
        self.respond(
            "graph_explore",
            nodes=[
                {"id": "a", "labels": ["Product"], "props": {"name": "Card", "risk_score": 0.5}},
                {
                    "id": "b",
                    "labels": ["ResolutionPattern"],
                    "props": {
                        "pattern_type": "Closed",
                        "success_rate": 0.99,
                        "description": "Imaginary guarantee",
                    },
                },
            ],
            edges=[
                {"source": "a", "target": "b", "type": "RESOLVED_WITH"},
                {"source": "a", "target": "b", "type": "VIOLATED"},
            ],
        )
        page = AppTest.from_file(str(PAGES / "graph_explorer.py")).run(timeout=15)
        self.assertFalse(page.exception)
        canvas = page.get("iframe")[0].proto.srcdoc
        self.assertIn("REPORTED_RESPONSE", canvas)
        for unsupported in (
            "success_rate",
            "Imaginary guarantee",
            "risk_score",
            "VIOLATED",
            "RESOLVED_WITH",
        ):
            self.assertNotIn(unsupported, canvas)

    def detail(self, *, checks, verdict="passed", scope=True, role="analyst", version=3):
        self.respond("current_user", role=role)
        self.respond(
            "get_complaint",
            id="case",
            company="Bank",
            product="Card",
            issue="Payment",
            date_received=None,
            created_at="2026-01-03",
            classification_outcome="manual",
            sentiment="neutral",
            urgency=2,
            intent="information_request",
            status="draft_ready",
            state=None,
            sub_product=None,
            sub_issue=None,
            priority_score=None,
            narrative="Please review my account.",
            company_response=None,
            case_version=3,
        )
        matches = {
            "items": [
                {
                    "id": "earlier",
                    "date_received": "2026-01-02",
                    "company": "Example",
                    "product": "Card",
                    "sentiment": "neutral",
                    "status": "pending",
                    "similarity_score": 0.83,
                    "narrative_preview": "Earlier public excerpt",
                    "company_response": "Closed",
                }
            ]
        }
        if scope:
            matches["scope"] = "earlier_public"
        self.respond("similar_complaints", **matches)
        self.respond(
            "get_resolution",
            id="draft",
            complaint_id="case",
            case_version=version,
            version=2,
            draft_text="Saved text",
            guardrail_status=verdict,
            guardrail_checks=checks,
            guardrail_notes=None,
            guardrail_violations=None,
            reasoning_summary="Two tools ran.",
        )
        self.enterContext(patch.object(api_client, "list_revisions", return_value=[]))
        page = AppTest.from_file(str(PAGES / "complaint_detail.py"))
        page.session_state["detail_complaint_id"] = "case"
        page.run(timeout=15)
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        return page

    def test_skipped_and_unavailable_are_visible_and_cannot_enable_approval(self):
        page = self.detail(
            checks={
                "structural": "passed",
                "content_safety": "passed",
                "regulatory_accuracy": "skipped",
                "tone": "unavailable",
            }
        )
        text = [element.value for element in page.markdown]
        self.assertEqual(text.count("✅ Passed"), 2)
        self.assertIn("⏭️ Skipped", text)
        self.assertIn("⚠️ Unavailable", text)
        self.assertTrue(next(b for b in page.button if b.label.startswith("Approve")).disabled)
        self.assertIn("Earlier public excerpt", [t.value for t in page.text])
        self.assertIn("Drafting steps", [e.label for e in page.expander])

    def test_legacy_api_never_displays_missing_checks_as_passed_or_unverified_hits(self):
        page = self.detail(checks=None, scope=False, role="viewer")
        text = [element.value for element in page.markdown]
        self.assertEqual(text.count("❔ Unknown"), 4)
        self.assertNotIn("✅ Passed", text)
        self.assertFalse(any(b.label.startswith("Approve") for b in page.button))
        self.assertNotIn("Earlier public excerpt", [t.value for t in page.text])
        self.assertTrue(any("Matches are hidden" in t.value for t in page.info))

    def test_deterministic_failure_and_stale_case_disable_review(self):
        page = self.detail(
            checks={
                "structural": "failed",
                "content_safety": "passed",
                "regulatory_accuracy": "skipped",
                "tone": "skipped",
            },
            verdict="failed",
            version=2,
        )
        text = [element.value for element in page.markdown]
        self.assertEqual(text.count("⏭️ Skipped"), 2)
        self.assertIn("❌ Failed", text)
        self.assertTrue(any("case changed" in t.value for t in page.warning))
        self.assertTrue(next(b for b in page.button if b.label.startswith("Approve")).disabled)

    def test_matching_source_displays_version_excerpt_and_review_limits(self):
        source = {
            "citation": {
                "source_id": "example",
                "label": "Example 2023 edition",
                "version": "2023",
                "excerpt": "Exact historical excerpt",
            },
            "url": "https://www.govinfo.gov/content/pkg/example",
            "scope": "Synthetic case",
            "text_checked_on": "2026-12-29",
            "effective_date": None,
        }
        page = self.detail(
            checks={
                "structural": "passed",
                "content_safety": "passed",
                "tone": "passed",
                "regulatory_accuracy": "passed",
                "sources": [source],
            }
        )
        self.assertTrue(any("Example 2023 edition" in e.label for e in page.expander))
        self.assertIn("Exact historical excerpt", [t.value for t in page.text])
        self.assertIn(source["url"], [t.value for t in page.text])
        self.assertTrue(any("effective date unverified" in t.value for t in page.caption))
