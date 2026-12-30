"""Staff queue guidance, filters and compatibility with a pre-worklist API."""

import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import api_client

PAGE = Path(__file__).resolve().parents[1] / "pages" / "triage_queue.py"


def row(**changes):
    data = {
        "id": "one",
        "case_version": 3,
        "input_revision": 1,
        "product": "Card",
        "company": "Example",
        "intent": "information_request",
        "urgency": 5,
        "priority_score": 0.8,
        "sentiment": "negative",
        "status": "classified",
        "classification_outcome": "manual",
        "narrative_preview": "Review the charge.",
        "date_received": None,
        "created_at": "2026-01-01T00:00:00",
        "work_reason": "Triage complete",
        "next_action": "Prepare a response",
    }
    return {**data, **changes}


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(httpx.Client, "request", side_effect=AssertionError))
        self.user = self.enterContext(
            patch.object(api_client, "current_user", return_value={"role": "analyst"})
        )
        self.demo = self.enterContext(patch.object(api_client, "is_demo", return_value=False))
        self.facets = self.enterContext(
            patch.object(
                api_client, "facets", return_value={"products": ["Card"], "companies": ["Example"]}
            )
        )
        self.queue = self.enterContext(
            patch.object(api_client, "triage_queue", side_effect=self.reply)
        )
        self.items = [row()]
        self.page = AppTest.from_file(str(PAGE))

    def reply(self, **kwargs):
        view = kwargs.get("work_view")
        return {
            "work_view": view,
            "items": self.items,
            "total": len(self.items),
            "offset": kwargs["offset"],
            "counts": {"ready": 1, "blocked": 2, "processing": 0, "completed": 1, "history": 0},
        }

    def render(self):
        self.page.run(timeout=15)
        self.assertFalse(self.page.exception)
        self.assertFalse(self.page.error)

    def test_ready_blocked_and_refresh(self):
        self.render()
        self.assertEqual(self.queue.call_args.kwargs["work_view"], "ready")
        df = self.page.dataframe[0].value
        self.assertEqual(df.loc[0, "next_action"], "Prepare a response")
        self.assertTrue(any("Blocked 2" in node.value for node in self.page.caption))
        self.page.number_input[0].set_value(2)
        self.render()
        self.assertEqual(self.queue.call_args.kwargs["offset"], 50)
        self.items = [
            row(
                work_reason="Classification failed",
                next_action="Triage manually",
                priority_score=None,
                urgency=None,
            )
        ]
        self.page.selectbox[0].select("Blocked")
        self.render()
        self.assertEqual(
            self.queue.call_args.kwargs, {"limit": 50, "offset": 0, "work_view": "blocked"}
        )
        self.assertEqual(
            self.page.dataframe[0].value.loc[0, "work_reason"], "Classification failed"
        )
        next(b for b in self.page.button if b.label == "Refresh queue").click()
        self.render()
        self.facets.clear.assert_called_once()
        self.assertTrue(any("15 minutes" in node.value for node in self.page.caption))

    def test_unconfirmed_work_view_is_labelled_as_general_queue(self):
        self.queue.side_effect = None
        item = row()
        del item["work_reason"], item["next_action"]
        self.queue.return_value = {"total": 1, "offset": 0, "items": [item]}
        self.render()
        self.assertTrue(any("general queue" in node.value for node in self.page.warning))
        self.assertNotIn("next_action", self.page.dataframe[0].value.columns)

    def test_no_ready_cases_directs_staff_to_manual_work(self):
        self.items = []
        self.render()
        self.assertTrue(any("Open Blocked" in node.value for node in self.page.info))

    def test_viewer_and_demo_use_the_general_queue(self):
        for role, demo in (("viewer", False), ("admin", True)):
            self.user.return_value = {"role": role}
            self.demo.return_value = demo
            self.render()
            self.assertNotIn("work_view", self.queue.call_args.kwargs)
            self.assertFalse(any(widget.label == "Work view" for widget in self.page.selectbox))
            self.assertNotIn("work_reason", self.page.dataframe[0].value.columns)
