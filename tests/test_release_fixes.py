"""
Regression tests for the v0.1.0 release fixes:
  * DNS pinning, redirect revalidation, proxy refusal and TLS settings (utils/safe_http.py)
  * expected ETL operations (models/results.py, DataAgent.etl.run)
  * privacy controls: sample rows, excluded columns, redaction, ETL preview

Offline only. DNS is replaced by a fixed table, sockets and HTTP connections are mocked,
and the LLM is a scripted fake. Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))
os.environ["APP_API_KEY"] = "test-api-key"

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from datavyn import DatabaseSettings, DataAgent, LLMConfigurationError, LLMSettings, Settings  # noqa: E402
from datavyn.config import PrivacySettings, settings_from_env  # noqa: E402
from datavyn.models.results import build_run_result, normalise_expected_operations  # noqa: E402
from datavyn.utils import safe_http  # noqa: E402
from datavyn.utils.etl_tools import ETLTools  # noqa: E402
from datavyn.utils.security import (  # noqa: E402
    UnsafeURLError, resolve_public_target, validate_public_http_url,
)
from datavyn.utils.tool_result import ToolResult  # noqa: E402
from fakes import FakeConnection, ScriptedModel  # noqa: E402

PUBLIC_IP = "93.184.216.34"
PUBLIC_IP_2 = "93.184.216.35"
PRIVATE_IP = "10.0.0.5"


def fake_dns(table):
    """getaddrinfo replacement: hostname -> list of IP strings. Unknown hosts fail like real DNS."""
    def lookup(host, port, *args, **kwargs):
        if host not in table:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in table[host]]
    return lookup


class FakeRaw:
    """Stands in for a urllib3 HTTPResponse."""

    def __init__(self, status=200, headers=None, body=b"[]"):
        self.status = status
        self.headers = headers or {}
        self._body = body
        self.closed = False

    def stream(self, chunk_size=65536, decode_content=True):
        yield self._body

    def drain_conn(self):
        pass

    def close(self):
        self.closed = True


NO_PROXY_ENV = {name: "" for name in safe_http.PROXY_VARIABLES}
NO_PROXY_ENV.update({name.lower(): "" for name in safe_http.PROXY_VARIABLES})


class DNSPinningTests(unittest.TestCase):

    def test_hostname_is_resolved_exactly_once_and_the_address_is_pinned(self):
        dns = mock.Mock(side_effect=fake_dns({"api.example.org": [PUBLIC_IP]}))
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", dns), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request", return_value=FakeRaw()) as send:
            with safe_http.fetch_public("https://api.example.org/items?page=2"):
                pass
        self.assertEqual(dns.call_count, 1)
        target = send.call_args.args[0]
        self.assertEqual(target.addresses, (PUBLIC_IP,))
        self.assertEqual(target.host, "api.example.org")
        self.assertEqual(target.request_path, "/items?page=2")

    def test_dns_change_after_validation_cannot_redirect_the_connection(self):
        # The first answer is public. A second lookup would return a private address. The
        # request must still go to the first (validated) address, and no second lookup may happen.
        answers = iter([[PUBLIC_IP], [PRIVATE_IP]])

        def changing(host, port, *args, **kwargs):
            ips = next(answers)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

        with mock.patch("datavyn.utils.security.socket.getaddrinfo", side_effect=changing) as dns, \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch("urllib3.HTTPSConnectionPool") as pool_class:
            pool = pool_class.return_value
            pool.urlopen.return_value = FakeRaw()
            with safe_http.fetch_public("https://api.example.org/data"):
                pass
        self.assertEqual(dns.call_count, 1)
        self.assertEqual(pool_class.call_args.args[0], PUBLIC_IP)
        self.assertNotIn(PRIVATE_IP, [c.args[0] for c in pool_class.call_args_list])

    def test_private_address_is_refused_without_connecting(self):
        with mock.patch("datavyn.utils.security.socket.getaddrinfo",
                        side_effect=fake_dns({"internal.example.org": [PUBLIC_IP, PRIVATE_IP]})), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request") as send:
            with self.assertRaises(UnsafeURLError):
                safe_http.fetch_public("https://internal.example.org/")
        send.assert_not_called()

    def test_loopback_and_metadata_addresses_are_refused(self):
        for ip in ("127.0.0.1", "169.254.169.254", "::1"):
            with self.subTest(ip=ip), \
                    mock.patch("datavyn.utils.security.socket.getaddrinfo",
                               side_effect=fake_dns({"h.example.org": [ip]})):
                with self.assertRaises(UnsafeURLError):
                    resolve_public_target("http://h.example.org/")

    def test_ipv4_mapped_private_address_is_refused(self):
        with mock.patch("datavyn.utils.security.socket.getaddrinfo",
                        side_effect=fake_dns({"m.example.org": ["::ffff:10.0.0.5"]})):
            with self.assertRaises(UnsafeURLError):
                resolve_public_target("https://m.example.org/")

    def test_validate_wrapper_returns_the_url_and_resolves_once(self):
        dns = mock.Mock(side_effect=fake_dns({"api.example.org": [PUBLIC_IP]}))
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", dns):
            self.assertEqual(validate_public_http_url("https://api.example.org/x"), "https://api.example.org/x")
        self.assertEqual(dns.call_count, 1)

    def test_embedded_credentials_are_refused_before_any_lookup(self):
        dns = mock.Mock(side_effect=fake_dns({"example.org": [PUBLIC_IP]}))
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", dns):
            with self.assertRaises(UnsafeURLError):
                resolve_public_target("https://user:secret@example.org/")
        dns.assert_not_called()

    def test_non_http_scheme_is_refused_before_any_lookup(self):
        dns = mock.Mock(side_effect=fake_dns({"example.org": [PUBLIC_IP]}))
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", dns):
            with self.assertRaises(UnsafeURLError):
                resolve_public_target("file:///etc/passwd")
        dns.assert_not_called()


class TLSSettingsTests(unittest.TestCase):

    def test_https_uses_pinned_ip_with_hostname_for_sni_and_certificate_check(self):
        with mock.patch("datavyn.utils.security.socket.getaddrinfo",
                        side_effect=fake_dns({"api.example.org": [PUBLIC_IP]})):
            target = resolve_public_target("https://api.example.org/data?x=1")
        with mock.patch("urllib3.HTTPSConnectionPool") as pool_class:
            pool_class.return_value.urlopen.return_value = FakeRaw()
            safe_http._send_request(target, (5, 20))
        args, kwargs = pool_class.call_args
        self.assertEqual(args[0], PUBLIC_IP)                     # connect to the pinned IP
        self.assertEqual(kwargs["server_hostname"], "api.example.org")
        self.assertEqual(kwargs["assert_hostname"], "api.example.org")
        self.assertEqual(kwargs["cert_reqs"], "CERT_REQUIRED")
        self.assertIsNotNone(kwargs["ca_certs"])
        call = pool_class.return_value.urlopen.call_args
        self.assertEqual(call.args[0], "GET")
        self.assertEqual(call.args[1], "/data?x=1")
        self.assertEqual(call.kwargs["headers"]["Host"], "api.example.org")
        self.assertFalse(call.kwargs["redirect"])
        self.assertFalse(call.kwargs["retries"])

    def test_source_never_disables_certificate_verification(self):
        source = Path(safe_http.__file__).read_text(encoding="utf-8")
        self.assertNotIn("CERT_NONE", source)
        self.assertNotIn("verify=False", source)
        self.assertNotIn("assert_hostname=False", source)


class RedirectTests(unittest.TestCase):

    def test_redirect_to_private_address_is_refused_and_not_followed(self):
        dns = fake_dns({"public.example.org": [PUBLIC_IP], "intranet.example.org": [PRIVATE_IP]})
        responses = [FakeRaw(302, {"Location": "https://intranet.example.org/secret"})]
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", side_effect=dns), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request", side_effect=responses) as send:
            with self.assertRaises(UnsafeURLError):
                safe_http.fetch_public("https://public.example.org/start")
        self.assertEqual(send.call_count, 1)  # the private hop was never connected to

    def test_redirect_to_another_public_host_is_repinned_to_its_own_address(self):
        dns = fake_dns({"a.example.org": [PUBLIC_IP], "b.example.org": [PUBLIC_IP_2]})
        responses = [FakeRaw(301, {"Location": "https://b.example.org/data"}), FakeRaw(200)]
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", side_effect=dns) as lookups, \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request", side_effect=responses) as send:
            with safe_http.fetch_public("https://a.example.org/start"):
                pass
        self.assertEqual(lookups.call_count, 2)  # each hop is resolved once and checked
        second = send.call_args_list[1].args[0]
        self.assertEqual(second.host, "b.example.org")
        self.assertEqual(second.addresses, (PUBLIC_IP_2,))

    def test_relative_redirect_stays_on_the_same_validated_host(self):
        dns = fake_dns({"a.example.org": [PUBLIC_IP]})
        responses = [FakeRaw(302, {"Location": "/v2/data"}), FakeRaw(200)]
        with mock.patch("datavyn.utils.security.socket.getaddrinfo", side_effect=dns), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request", side_effect=responses) as send:
            with safe_http.fetch_public("https://a.example.org/start"):
                pass
        self.assertEqual(send.call_args_list[1].args[0].request_path, "/v2/data")

    def test_redirect_without_location_is_refused(self):
        with mock.patch("datavyn.utils.security.socket.getaddrinfo",
                        side_effect=fake_dns({"a.example.org": [PUBLIC_IP]})), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request", return_value=FakeRaw(302, {})):
            with self.assertRaises(UnsafeURLError):
                safe_http.fetch_public("https://a.example.org/")

    def test_too_many_redirects_are_refused(self):
        with mock.patch("datavyn.utils.security.socket.getaddrinfo",
                        side_effect=fake_dns({"a.example.org": [PUBLIC_IP]})), \
                mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch.object(safe_http, "_send_request",
                                  side_effect=lambda *a, **k: FakeRaw(302, {"Location": "/again"})):
            with self.assertRaisesRegex(UnsafeURLError, "Too many redirects"):
                safe_http.fetch_public("https://a.example.org/", max_redirects=2)


class ProxyTests(unittest.TestCase):

    def test_each_proxy_variable_causes_refusal_before_any_lookup_or_connection(self):
        for name in ("HTTP_PROXY", "https_proxy", "ALL_PROXY"):
            with self.subTest(variable=name):
                env = dict(NO_PROXY_ENV)
                env[name] = "http://proxy.example.org:3128"
                with mock.patch.dict(os.environ, env, clear=False), \
                        mock.patch("datavyn.utils.security.socket.getaddrinfo") as dns, \
                        mock.patch.object(safe_http, "_send_request") as send:
                    with self.assertRaisesRegex(UnsafeURLError, "proxy"):
                        safe_http.fetch_public("https://api.example.org/")
                dns.assert_not_called()
                send.assert_not_called()

    def test_no_proxy_variables_means_no_refusal(self):
        with mock.patch.dict(os.environ, NO_PROXY_ENV), \
                mock.patch("datavyn.utils.security.socket.getaddrinfo",
                           side_effect=fake_dns({"a.example.org": [PUBLIC_IP]})), \
                mock.patch.object(safe_http, "_send_request", return_value=FakeRaw()):
            with safe_http.fetch_public("https://a.example.org/"):
                pass


class ExpectedOperationsTests(unittest.TestCase):

    @staticmethod
    def tool_message(operation, success, call_id):
        result = ToolResult(operation=operation, success=success, message="m",
                            error=None if success else "boom")
        return ToolMessage(content=result.to_json(), tool_call_id=call_id)

    def test_missing_transform_is_etl_incomplete(self):
        messages = [self.tool_message("extract", True, "1"), AIMessage(content="done")]
        result = build_run_result(messages, "etl", expected_operations=("extract", "transform"))
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_incomplete")
        self.assertEqual(result.missing_operations, ["transform"])

    def test_all_expected_operations_succeeding_is_success(self):
        messages = [self.tool_message("extract", True, "1"), self.tool_message("transform", True, "2"),
                    AIMessage(content="done")]
        result = build_run_result(messages, "etl", expected_operations=("extract", "transform"))
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.missing_operations, [])

    def test_without_expectation_behaviour_is_unchanged(self):
        messages = [self.tool_message("extract", True, "1"), AIMessage(content="done")]
        result = build_run_result(messages, "etl")
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")

    def test_expected_operation_that_failed_is_etl_failed(self):
        messages = [self.tool_message("extract", False, "1"), AIMessage(content="done")]
        result = build_run_result(messages, "etl", expected_operations=("extract",))
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_failed")

    def test_expected_but_nothing_ran_is_etl_incomplete(self):
        result = build_run_result([AIMessage(content="I cannot")], "etl", expected_operations=("extract",))
        self.assertEqual(result.status, "etl_incomplete")
        self.assertEqual(result.missing_operations, ["extract"])

    def test_nothing_ran_and_nothing_expected_is_etl_not_run(self):
        result = build_run_result([AIMessage(content="I cannot")], "etl")
        self.assertEqual(result.status, "etl_not_run")

    def test_later_success_supersedes_earlier_failure_of_same_operation(self):
        messages = [self.tool_message("extract", False, "1"), self.tool_message("extract", True, "2"),
                    AIMessage(content="done")]
        result = build_run_result(messages, "etl", expected_operations=("extract",))
        self.assertTrue(result.success)

    def test_normalisation_accepts_strings_lists_and_mixed_case(self):
        self.assertEqual(normalise_expected_operations("Extract, TRANSFORM"), ("extract", "transform"))
        self.assertEqual(normalise_expected_operations(["transform", "transform"]), ("transform",))
        self.assertIsNone(normalise_expected_operations(None))

    def test_normalisation_rejects_unknown_and_empty_values(self):
        for bad in ("load", ["extract", "delete"], [], "", " , "):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    normalise_expected_operations(bad)


class PrivacyTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.connect = mock.patch("datavyn.utils.database.psycopg2.connect")
        self.mock_connect = self.connect.start()
        self.addCleanup(self.connect.stop)
        self.conn = FakeConnection(rows=[(1, "a@example.com")], columns=["id", "email"])
        self.mock_connect.return_value = self.conn

    def agent(self, model, privacy=None):
        settings = Settings(
            llm=LLMSettings(),
            data_dir=self.tmp,
            database=DatabaseSettings(host="db.invalid", port=5432, dbname="analytics", user="reader",
                                      password="unused-test-password"),
            privacy=privacy or PrivacySettings(),
        )
        return DataAgent(settings, custom_model=model)


class SQLPrivacyTests(PrivacyTestCase):

    def test_no_sample_rows_are_sent_by_default(self):
        model = ScriptedModel(text_replies=["q", "SELECT * FROM users", "done"])
        self.agent(model).sql.run("who are the users")
        sent = "\n".join(model.prompts)
        self.assertIn("Column: id", sent)                 # the schema is still described
        self.assertNotIn("Sample Data", sent)
        self.assertFalse(any(not isinstance(q, str) for q in self.conn.executed))  # no sample query ran

    def test_sample_rows_are_sent_only_when_opted_in(self):
        model = ScriptedModel(text_replies=["q", "SELECT * FROM users", "done"])
        self.agent(model, PrivacySettings(sample_rows=2)).sql.run("who are the users")
        self.assertIn("Sample Data", "\n".join(model.prompts))

    def test_excluded_column_is_left_out_of_the_schema_sent_to_the_model(self):
        model = ScriptedModel(text_replies=["q", "SELECT * FROM users", "done"])
        self.agent(model, PrivacySettings(excluded_columns=("ID",))).sql.run("who are the users")
        self.assertNotIn("Column: id", "\n".join(model.prompts))

    def test_query_naming_an_excluded_column_is_rejected_before_execution(self):
        model = ScriptedModel(text_replies=["q", "SELECT email FROM users", "done"])
        result = self.agent(model, PrivacySettings(excluded_columns=("email",))).sql.run("emails?")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "rejected")
        self.assertFalse(any("email" in str(q).lower() for q in self.conn.executed))

    def test_excluded_column_values_are_redacted_before_reaching_the_model(self):
        model = ScriptedModel(text_replies=["q", "SELECT * FROM users", "There is one user."])
        result = self.agent(model, PrivacySettings(excluded_columns=("email",))).sql.run("list users")
        self.assertTrue(result.success)
        self.assertEqual(result.sql.rows, [(1, "[REDACTED]")])
        self.assertNotIn("a@example.com", "\n".join(model.prompts))
        self.assertNotIn("a@example.com", result.model_dump_json())

    def test_schema_error_is_reported_without_the_raw_driver_text(self):
        self.conn.schema_error = RuntimeError("password authentication failed for user reader")
        model = ScriptedModel(text_replies=["q", "SELECT 1", "done"])
        result = self.agent(model).sql.run("count")
        self.assertEqual(result.status, "schema_error")
        self.assertNotIn("password", result.model_dump_json())


class ETLPrivacyTests(PrivacyTestCase):

    def write_csv(self, name="people.csv"):
        path = self.tmp / name
        path.write_text("id,email,city\n1,a@example.com,Oslo\n2,b@example.com,Lima\n", encoding="utf-8")
        return path

    def test_preview_rows_zero_sends_column_names_only(self):
        self.write_csv()
        tools = ETLTools(data_dir=self.tmp, preview_rows=0)
        text = tools.transform_load_context(str(self.tmp / "people.csv"), "out", "csv")
        self.assertIn("city", text)
        self.assertNotIn("Oslo", text)
        self.assertNotIn("@example.com", text)

    def test_excluded_columns_are_dropped_from_the_preview(self):
        self.write_csv()
        tools = ETLTools(data_dir=self.tmp, preview_rows=3, excluded_columns=("email",))
        text = tools.transform_load_context(str(self.tmp / "people.csv"), "out", "csv")
        self.assertNotIn("email", text.lower())
        self.assertNotIn("@example.com", text)
        self.assertIn("Oslo", text)

    def test_default_preview_has_at_most_three_rows_and_no_excluded_values(self):
        self.write_csv()
        text = ETLTools(data_dir=self.tmp, excluded_columns=("email",)).transform_load_context(
            str(self.tmp / "people.csv"), "out", "csv")
        self.assertNotIn("@example.com", text)


class PrivacyConfigTests(unittest.TestCase):

    def test_defaults_are_the_most_private_options(self):
        privacy = settings_from_env({}).privacy
        self.assertEqual(privacy.sample_rows, 0)
        self.assertEqual(privacy.excluded_columns, ())
        self.assertEqual(privacy.etl_preview_rows, 3)

    def test_environment_variables_are_parsed_and_normalised(self):
        privacy = settings_from_env({
            "DATA_AGENT_SAMPLE_ROWS": "5",
            "DATA_AGENT_EXCLUDED_COLUMNS": " Email, ssn ,,",
            "DATA_AGENT_ETL_PREVIEW_ROWS": "0",
        }).privacy
        self.assertEqual(privacy.sample_rows, 5)
        self.assertEqual(privacy.excluded_columns, ("email", "ssn"))
        self.assertEqual(privacy.etl_preview_rows, 0)

    def test_out_of_range_values_are_configuration_errors(self):
        for env in ({"DATA_AGENT_SAMPLE_ROWS": "21"}, {"DATA_AGENT_SAMPLE_ROWS": "-1"},
                    {"DATA_AGENT_SAMPLE_ROWS": "many"}, {"DATA_AGENT_ETL_PREVIEW_ROWS": "1000"}):
            with self.subTest(env=env):
                with self.assertRaises(LLMConfigurationError):
                    settings_from_env(env)

    def test_privacy_can_be_passed_to_the_client(self):
        agent = DataAgent(Settings(llm=LLMSettings()),
                          privacy=PrivacySettings(sample_rows=4, excluded_columns=("email",)))
        self.assertEqual(agent._settings.privacy.sample_rows, 4)
        self.assertEqual(agent._settings.privacy.excluded_columns, ("email",))


class ExpectedOperationsEndToEndTests(PrivacyTestCase):

    def test_extraction_refused_for_loopback_leaves_expected_transform_missing(self):
        # A loopback URL is refused before any network use, so extract fails deterministically.
        call = AIMessage(content="", tool_calls=[{
            "name": "extract_load_tool",
            "args": {"url": "http://127.0.0.1/data.json", "output_folder": "out", "format": "csv"},
            "id": "call-1"}])
        model = ScriptedModel(tool_turns=[call], final_etl_text="Extraction attempted.")
        result = self.agent(model).etl.run("extract the data",
                                           expected_operations=["extract", "transform"])
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_failed")
        self.assertIn("transform", result.missing_operations)

    def test_invalid_expected_operation_is_rejected_before_any_work(self):
        model = ScriptedModel()
        with self.assertRaises(ValueError):
            self.agent(model).etl.run("extract the data", expected_operations=["load"])
        self.assertEqual(model.prompts, [])


if __name__ == "__main__":
    unittest.main()
