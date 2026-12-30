"""Every demo step must render on its real page, including during an outage."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import api_client
import tour

ROOT = Path(__file__).resolve().parents[1]


class TourTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(api_client, "is_demo", return_value=True))
        self.enterContext(patch.object(api_client, "current_user", return_value={"role": "viewer"}))
        self.requests = self.enterContext(
            patch.object(
                api_client, "_request", side_effect=api_client.ApiError(503, "Offline fixture")
            )
        )

    def test_each_step_renders_and_the_last_step_finishes(self):
        for index, step in enumerate(tour.STEPS):
            with self.subTest(page=step["page"], step=index):
                app = AppTest.from_file(str(ROOT / step["file"]))
                app.session_state["tour_step"] = index
                app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertTrue(any(step["title"] in m.value for m in app.markdown))
                self.assertEqual(app.button(key="tour_back").disabled, index == 0)
                if index == len(tour.STEPS) - 1:
                    app.button(key="tour_next").click().run(timeout=15)
                    self.assertFalse(app.exception)
                    self.assertIsNone(app.session_state["tour_step"])
                    self.assertFalse(any(b.key == "tour_next" for b in app.button))
        self.assertTrue(all(call.args[0] == "GET" for call in self.requests.call_args_list))

    def test_demo_can_leave_the_tour_when_the_workspace_is_unavailable(self):
        app = AppTest.from_file(str(ROOT / "pages/workspace.py")).run(timeout=15)
        self.assertFalse(app.exception)
        self.assertTrue(any("Offline fixture" in node.value for node in app.error))
        app.button(key="tour_skip").click().run(timeout=15)
        self.assertIsNone(app.session_state["tour_step"])

    def test_workspace_in_demo_never_requests_staff_job_details(self):
        board = {
            "total": 2,
            "pending": 1,
            "classified": 0,
            "escalated": 1,
            "agent_triggered": 0,
            "draft_ready": 0,
            "needs_review": 0,
            "response_approved": 0,
            "resolved": 0,
            "classification_unavailable": 0,
            "jobs": [],
            "admission_limit": 10,
        }
        with (
            patch.object(api_client, "workspace_board", return_value=board),
            patch.object(api_client, "current_user", return_value={"role": "admin"}),
            patch.object(api_client, "failed_jobs", side_effect=AssertionError),
        ):
            app = AppTest.from_file(str(ROOT / "pages/workspace.py")).run(timeout=15)
            self.assertFalse(app.exception)
            controls = [b for b in app.button if b.label.startswith("Enqueue")]
            self.assertEqual(len(controls), 2)
            self.assertTrue(all(b.disabled for b in controls))
