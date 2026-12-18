"""Exercise the existing dashboard against the viewer authentication contract."""

import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

SCREEN = """
import api_client, auth, streamlit as st
if api_client.is_authenticated():
    st.write(api_client.current_user()["role"])
else:
    auth.render_login_page()
"""


class ViewerEntryTest(unittest.TestCase):
    def check_role(self, role, *, legacy=False):
        calls = []

        def request(method, path, **kwargs):
            calls.append((method, path))
            if path == "/auth/capabilities":
                if legacy:
                    return httpx.Response(404, json={"detail": "Not Found"})
                return httpx.Response(200, json={"public_registration_enabled": False})
            if path == "/auth/login":
                return httpx.Response(200, json={"access_token": "synthetic"})
            if path == "/auth/me":
                return httpx.Response(200, json={"role": role})
            raise AssertionError(path)

        with patch.object(httpx.Client, "request", side_effect=request):
            screen = AppTest.from_string(SCREEN).run()
            self.assertFalse(screen.exception)
            screen.button[0].click().run()
            self.assertFalse(screen.exception)
            self.assertEqual(calls.count(("POST", "/auth/login")), 1)
            self.assertNotIn(("POST", "/auth/register"), calls)
            return screen

    def test_viewer(self):
        self.assertEqual(self.check_role("viewer").markdown[0].value, "viewer")

    def test_viewer_on_legacy_api(self):
        self.assertEqual(self.check_role("viewer", legacy=True).markdown[0].value, "viewer")

    def test_elevated_account_rejected(self):
        self.assertIn("viewer", self.check_role("admin").error[0].value)
