"""
Offline tests for Step 1: proxy-aware client IP, JSON logging with redaction, /health.
Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import json
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ["APP_API_KEY"] = "test-api-key"

from starlette.requests import Request  # noqa: E402

from data_agent.utils import observability  # noqa: E402


def make_request(peer="203.0.113.9", forwarded=None):
    headers = []
    if forwarded is not None:
        headers.append((b"x-forwarded-for", forwarded.encode()))
    scope = {"type": "http", "method": "GET", "path": "/", "headers": headers,
             "client": (peer, 5555)}
    return Request(scope)


class ClientIPTests(unittest.TestCase):

    def test_default_ignores_forwarded_headers(self):
        # Without a proxy, a client-supplied X-Forwarded-For must not change identity.
        with mock.patch.dict(os.environ, {}, clear=True):
            req = make_request(peer="203.0.113.9", forwarded="1.2.3.4")
            self.assertEqual(observability.client_ip(req), "203.0.113.9")

    def test_one_trusted_proxy_uses_entry_it_appended(self):
        # Client prepends a fake address; the proxy appends the real one last.
        with mock.patch.dict(os.environ, {"TRUSTED_PROXY_HOPS": "1"}, clear=True):
            req = make_request(peer="10.0.0.2", forwarded="6.6.6.6, 198.51.100.7")
            self.assertEqual(observability.client_ip(req), "198.51.100.7")

    def test_spoofed_prefix_cannot_change_identity(self):
        with mock.patch.dict(os.environ, {"TRUSTED_PROXY_HOPS": "1"}, clear=True):
            a = make_request(peer="10.0.0.2", forwarded="1.1.1.1, 198.51.100.7")
            b = make_request(peer="10.0.0.2", forwarded="2.2.2.2, 198.51.100.7")
            self.assertEqual(observability.client_ip(a), observability.client_ip(b))

    def test_missing_or_invalid_header_falls_back_to_peer(self):
        with mock.patch.dict(os.environ, {"TRUSTED_PROXY_HOPS": "1"}, clear=True):
            self.assertEqual(observability.client_ip(make_request(peer="10.0.0.2")), "10.0.0.2")
            bad = make_request(peer="10.0.0.2", forwarded="not-an-ip")
            self.assertEqual(observability.client_ip(bad), "10.0.0.2")

    def test_invalid_hop_setting_is_treated_as_zero(self):
        with mock.patch.dict(os.environ, {"TRUSTED_PROXY_HOPS": "lots"}, clear=True):
            req = make_request(peer="203.0.113.9", forwarded="1.2.3.4")
            self.assertEqual(observability.client_ip(req), "203.0.113.9")


class LoggingTests(unittest.TestCase):

    def test_json_output_and_redaction(self):
        secret = "super-secret-value-123"
        with mock.patch.dict(os.environ, {"APP_API_KEY": secret}, clear=True):
            observability._load_secret_values()
            formatter = observability.JsonFormatter()
            record = logging.LogRecord("t", logging.INFO, __file__, 1,
                                       "leaked %s here", (secret,), None)
            line = formatter.format(record)
        payload = json.loads(line)  # must be valid JSON
        self.assertEqual(payload["level"], "INFO")
        self.assertNotIn(secret, line)
        self.assertIn("[REDACTED]", payload["msg"])

    def test_short_values_are_not_redacted(self):
        with mock.patch.dict(os.environ, {"password": "abc"}, clear=True):
            observability._load_secret_values()
            self.assertEqual(observability.redact("abc is fine"), "abc is fine")

    def test_extra_fields_included(self):
        record = logging.LogRecord("t", logging.INFO, __file__, 1, "request completed", (), None)
        record.request_id, record.status, record.path = "abc", 200, "/health"
        payload = json.loads(observability.JsonFormatter().format(record))
        self.assertEqual((payload["request_id"], payload["status"], payload["path"]), ("abc", 200, "/health"))


class EndpointTests(unittest.TestCase):

    def setUp(self):
        from fastapi.testclient import TestClient
        import data_agent.api.main_api as main_api
        self.main_api = main_api
        self.client = TestClient(main_api.app)

    def test_health_returns_ok_without_agent(self):
        with mock.patch.object(self.main_api, "get_agent") as get_agent:
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        get_agent.assert_not_called()

    def test_response_carries_request_id(self):
        response = self.client.get("/health")
        self.assertRegex(response.headers.get("X-Request-ID", ""), r"^[0-9a-f]{32}$")

    def test_spoofed_forwarded_header_does_not_bypass_rate_limit(self):
        limiter = self.main_api._SlidingWindowLimiter(2)
        headers = {"X-API-Key": "test-api-key"}
        fake_agent = mock.MagicMock()
        from data_agent.models.results import build_run_result
        fake_agent.invoke.return_value = {"messages": [], "route_response": "",
                                          "result": build_run_result([], None)}
        env = {"APP_API_KEY": "test-api-key"}  # keep the key; no proxy hops configured
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(self.main_api, "_limiter", limiter), \
             mock.patch.object(self.main_api, "get_agent", return_value=fake_agent):
            codes = []
            for i in range(3):
                h = dict(headers, **{"X-Forwarded-For": f"10.10.10.{i}"})
                codes.append(self.client.post("/chat", json={"message": "hi"}, headers=h).status_code)
        # Each request claimed a different forwarded IP, yet the third is still limited.
        self.assertEqual(codes[2], 429)


if __name__ == "__main__":
    unittest.main()
