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
                {"id": "b", "labels": ["Issue"], "props": {"name": "Refund"}},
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
        self.assertEqual(page.text_input[0].value, "Refund")
        explore.assert_called_with("Refund", depth=1)
