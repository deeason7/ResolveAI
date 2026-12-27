"""Exercise the real login screen with a simulated gateway and no network."""

import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import api_client

SCREEN = """
import api_client
import auth
import streamlit as st

if api_client.is_authenticated():
    st.write(api_client.current_user()["role"])
else:
    auth.render_login_page()
"""


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.elapsed = 0
        self.calls = []
        self.wake_at = 0
        self.settings = {"public_registration_enabled": False}
        self.status = 200
        self.login_timeout = False
        self.enterContext(patch.object(api_client, "monotonic", lambda: self.elapsed))
        self.enterContext(patch.object(api_client, "sleep", self.advance))
        self.enterContext(patch.object(httpx.Client, "request", side_effect=self.request))
        self.screen = AppTest.from_string(SCREEN)

    def advance(self, seconds):
        self.elapsed += seconds

    def request(self, method, path, **kwargs):
        self.calls.append((method, path))
        if path == "/auth/capabilities":
            if self.elapsed < self.wake_at:
                return httpx.Response(503)
            return httpx.Response(self.status, json=self.settings)
        if path == "/auth/logout":
            return httpx.Response(204)
        if path == "/auth/login":
            if self.login_timeout:
                raise httpx.ReadTimeout("private gateway diagnostics")
            return httpx.Response(200, json={"access_token": "test"})
        if path == "/auth/me":
            return httpx.Response(200, json={"role": "viewer"})
        raise AssertionError(path)

    def launch(self):
        self.screen.button[0].click().run()
        self.assertFalse(self.screen.exception)

    def test_cold_click_waits_for_ready_then_logs_in_once(self):
        self.screen.run()
        self.wake_at = 20
        self.launch()
        self.assertTrue(20 <= self.elapsed <= 30)
        self.assertEqual(self.calls[-2:], [("POST", "/auth/login"), ("GET", "/auth/me")])
        self.assertEqual(self.calls.count(("POST", "/auth/login")), 1)
        self.assertEqual(self.screen.markdown[0].value, "viewer")

    def test_outage_stops_and_retry_only_checks_access(self):
        self.wake_at = 90
        self.screen.run()
        self.assertFalse(self.screen.exception)
        self.assertTrue(self.screen.warning)
        self.assertLessEqual(self.elapsed, 30)
        self.assertEqual(len(self.calls), 6)
        self.wake_at = 0
        self.screen.button[1].click().run()
        self.assertFalse(self.screen.exception)
        self.assertTrue(self.screen.text_input)
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_missing_contract_never_submits(self):
        self.status = 404
        self.screen.run()
        self.launch()
        self.assertIn("versions", self.screen.error[0].value)
        self.assertEqual(self.calls, [("GET", "/auth/capabilities")] * 2)

    def test_invalid_settings_do_not_open_registration(self):
        self.settings = {"public_registration_enabled": "false"}
        self.screen.run()
        self.assertFalse(self.screen.exception)
        self.assertTrue(self.screen.warning)
        self.assertFalse(self.screen.text_input)

    def test_login_timeout_never_resubmits(self):
        self.screen.run()
        self.login_timeout = True
        self.launch()
        self.assertEqual(self.calls.count(("POST", "/auth/login")), 1)
        self.assertIn("try again", self.screen.error[0].value)
        self.assertNotIn("private", self.screen.error[0].value)

    def test_demo_after_staff_logout_opens_an_empty_detail_page(self):
        detail = Path(__file__).resolve().parents[1] / "pages/complaint_detail.py"
        self.screen = AppTest.from_string(
            f"""
import runpy
import api_client
import auth
import streamlit as st

if not api_client.is_authenticated():
    auth.render_login_page()
elif api_client.is_demo():
    runpy.run_path({str(detail)!r})
elif st.button("Sign out"):
    api_client.logout()
    st.rerun()
"""
        )
        state = self.screen.session_state
        state["access_token"] = "staff"
        state["user"] = {"role": "analyst"}
        state["detail_id_input"] = "previous-case"
        state["detail_complaint_id"] = "pending-handoff"
        self.screen.run()
        self.assertEqual(self.screen.button[0].label, "Sign out")
        self.screen.button[0].click().run()
        self.assertFalse(self.screen.exception)
        self.assertNotIn("detail_id_input", state)
        self.assertNotIn("detail_complaint_id", state)
        self.launch()
        self.assertEqual(self.screen.text_input[0].label, "Complaint ID")
        self.assertEqual(self.screen.text_input[0].value, "")
        self.assertIn("Open a complaint", self.screen.info[0].value)
        self.assertFalse(any("/complaints/" in path for _, path in self.calls))
