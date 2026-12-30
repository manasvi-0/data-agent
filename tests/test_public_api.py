"""
Public interface tests: DataAgent, agent.sql, agent.etl, lazy initialisation,
the ETL tool-call limit, schema-failure handling and credential redaction.
Offline only: a scripted fake model, a fake psycopg2 connection and mocked HTTP.

Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))
os.environ["APP_API_KEY"] = "test-api-key"

import psycopg2  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import datavyn  # noqa: E402
from datavyn import (  # noqa: E402
    DatabaseSettings, DataAgent, ETLAgent, LLMConfigurationError, LLMSettings, RunResult,
    SQLAgent, Settings, settings_from_env,
)
from datavyn.agents import etl_analyst  # noqa: E402
from datavyn.config import ETLSettings  # noqa: E402
from datavyn.utils.database import SchemaUnavailableError  # noqa: E402
from fakes import FakeConnection, ScriptedModel  # noqa: E402

SECRET_KEY = "sk-test-SECRET-KEY-98765"
DB_PASSWORD = "db-password-SECRET-4321"
PRIVATE_URL = "http://127.0.0.1:8080/users"
PUBLIC_URL = "https://8.8.8.8/users"


class FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._body = json.dumps(payload).encode()

    # Raw-response interface used by utils/safe_http.py
    headers = {}

    @property
    def status(self):
        return self.status_code

    def stream(self, chunk_size=65536, decode_content=True):
        return self.iter_content(chunk_size)

    def drain_conn(self):
        pass

    def release_conn(self):
        pass

    def close(self):
        pass

    def iter_content(self, chunk_size):
        yield self._body

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def extract_call(url, call_id, out):
    return AIMessage(content="", tool_calls=[{
        "name": "extract_load_tool",
        "args": {"url": url, "output_folder": out, "format": "csv"}, "id": call_id}])


def database():
    return DatabaseSettings(host="db.invalid", port=5432, dbname="analytics", user="reader",
                            password=DB_PASSWORD)


class PublicTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.connect = mock.patch("datavyn.utils.database.psycopg2.connect")
        self.mock_connect = self.connect.start()
        self.addCleanup(self.connect.stop)
        self.conn = FakeConnection(rows=[(2,)], columns=["count"])
        self.mock_connect.return_value = self.conn

    def agent(self, model=None, **kwargs):
        # Settings are built explicitly so the developer's own environment (or a .env loaded by an
        # imported module) cannot add a database or a model to these tests.
        settings = Settings(llm=LLMSettings(), data_dir=self.tmp)
        kwargs.setdefault("data_dir", self.tmp)
        if model is not None:
            kwargs["custom_model"] = model
        return DataAgent(settings, **kwargs)


# ----------------------------------------------------------------------------------------
# Lazy initialisation and the ETL-without-database path
# ----------------------------------------------------------------------------------------

class LazyInitialisationTests(PublicTestCase):

    def test_import_and_construction_open_no_connection_and_build_no_graph(self):
        with mock.patch("datavyn.utils.database.psycopg2.connect") as connect, \
                mock.patch("datavyn.client.build_datavyn") as build_router:
            agent = self.agent(ScriptedModel(), database=database())
            self.assertIsNone(agent._router_graph)
            self.assertIsNone(agent.sql._graph)
            self.assertIsNone(agent.etl._graph)
        connect.assert_not_called()
        build_router.assert_not_called()

    def test_etl_run_never_touches_the_database(self):
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, "c1", str(self.tmp / "e"))],
                              final_etl_text="stopped")
        agent = self.agent(model, database=database())  # database configured, but ETL must not use it
        agent.etl.run("extract the users")
        self.mock_connect.assert_not_called()

    def test_etl_only_usage_needs_no_database_configuration(self):
        model = ScriptedModel(route="etl", final_etl_text="nothing to do")
        agent = self.agent(model)  # no database at all
        result = agent.etl.run("extract the users")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_not_run")
        self.mock_connect.assert_not_called()

    def test_sql_without_database_is_a_structured_failure(self):
        agent = self.agent(ScriptedModel(route="sql", text_replies=["how many users", "SELECT 1"]))
        result = agent.sql.run("how many users")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "connection_error")

    def test_graph_is_built_once_and_reused(self):
        with mock.patch("datavyn.client.build_etl_analyst", wraps=etl_analyst.build_etl_analyst) as build:
            agent = self.agent(ScriptedModel(route="etl", final_etl_text="a"))  # the builder is captured here
            agent.etl.run("one")
            agent.etl.run("two")
        self.assertEqual(build.call_count, 1)


# ----------------------------------------------------------------------------------------
# Automatic routing and direct access
# ----------------------------------------------------------------------------------------

class RoutingTests(PublicTestCase):

    def test_run_routes_sql_questions_to_sql(self):
        model = ScriptedModel(route="sql", text_replies=["how many users", "SELECT count(*) FROM users",
                                                         "There are 2 users."])
        result = self.agent(model, database=database()).run("How many users are there?")
        self.assertIsInstance(result, RunResult)
        self.assertEqual(result.route, "sql")
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.message, "There are 2 users.")

    def test_run_routes_etl_requests_to_etl(self):
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, "c1", str(self.tmp / "e"))],
                              final_etl_text="done")
        result = self.agent(model).run("extract users")
        self.assertEqual(result.route, "etl")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_failed")

    def test_sql_direct_access_returns_run_result(self):
        result = self.agent(ScriptedModel(route="etl", text_replies=["q", "SELECT 1", "Two."]),
                            database=database()).sql.run("how many")
        self.assertIsInstance(result, RunResult)
        self.assertEqual(result.route, "sql")
        self.assertTrue(result.success)

    def test_sql_direct_access_empty_result_is_success(self):
        self.conn.rows = []
        result = self.agent(ScriptedModel(text_replies=["q", "SELECT 1", "None."]),
                            database=database()).sql.run("which users are banned")
        self.assertTrue(result.success)
        self.assertEqual(result.status, "empty")

    def test_sql_direct_access_rejects_writes(self):
        result = self.agent(ScriptedModel(text_replies=["q", "DROP TABLE users"]),
                            database=database()).sql.run("drop users")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "rejected")
        self.assertFalse(any("DROP" in str(q) for q in self.conn.executed))

    def test_etl_direct_access_returns_run_result(self):
        model = ScriptedModel(route="sql", final_etl_text="nothing")
        result = self.agent(model).etl.run("extract users")
        self.assertIsInstance(result, RunResult)
        self.assertEqual(result.route, "etl")

    def test_facades_are_exported_types(self):
        agent = self.agent(ScriptedModel())
        self.assertIsInstance(agent.sql, SQLAgent)
        self.assertIsInstance(agent.etl, ETLAgent)

    def test_empty_question_is_rejected_before_any_work(self):
        agent = self.agent(ScriptedModel())
        for bad in ("", "   ", None, 42):
            with self.assertRaises(ValueError):
                agent.run(bad)
            with self.assertRaises(ValueError):
                agent.sql.run(bad)
        self.assertIsNone(agent._router_graph)


# ----------------------------------------------------------------------------------------
# Configuration: developer-supplied provider, model, credentials, database, custom model
# ----------------------------------------------------------------------------------------

class ConfigurationTests(PublicTestCase):

    def test_keyword_arguments_override_settings(self):
        base = Settings(llm=LLMSettings(provider="openai", model="old"), data_dir=self.tmp)
        agent = DataAgent(base, provider="anthropic", model="new", api_key=SECRET_KEY)
        self.assertEqual(agent.settings.llm.provider, "anthropic")
        self.assertEqual(agent.settings.llm.model, "new")
        self.assertEqual(agent.settings.llm.api_key, SECRET_KEY)

    def test_settings_come_from_environment_when_not_given(self):
        env = {"DATA_AGENT_LLM_PROVIDER": "google", "DATA_AGENT_LLM_MODEL": "gem-x", "DATA_AGENT_ETL_MAX_TOOL_CALLS": "4"}
        with mock.patch.dict(os.environ, env, clear=True):
            agent = DataAgent()
        self.assertEqual(agent.settings.llm.provider, "google")
        self.assertEqual(agent.settings.llm.model, "gem-x")
        self.assertEqual(agent.settings.etl.max_tool_calls, 4)

    def test_no_model_configured_raises_configuration_error_on_use(self):
        settings = Settings(llm=LLMSettings(provider="openai", api_key="test-key-not-real"), data_dir=self.tmp)
        agent = DataAgent(settings)  # building is fine; the model is checked on use
        with self.assertRaisesRegex(LLMConfigurationError, "DATA_AGENT_LLM_MODEL"):
            agent.run("how many users")

    def test_developer_database_settings_are_used(self):
        agent = self.agent(ScriptedModel(text_replies=["q", "SELECT 1", "ok"]), database=database())
        agent.sql.run("how many")
        self.mock_connect.assert_called()
        self.assertEqual(self.mock_connect.call_args.kwargs["dbname"], "analytics")

    def test_max_tool_calls_must_be_a_positive_whole_number(self):
        for bad in (0, -1, 2.5, True, "3"):
            with self.assertRaises(ValueError):
                DataAgent(data_dir=self.tmp, max_tool_calls=bad)
        with self.assertRaises(ValueError):
            ETLSettings(max_tool_calls=0)

    def test_invalid_environment_limit_is_a_configuration_error(self):
        for bad in ("0", "abc", "-5"):
            with self.assertRaises(LLMConfigurationError):
                settings_from_env({"DATA_AGENT_ETL_MAX_TOOL_CALLS": bad})
        self.assertEqual(settings_from_env({"DATA_AGENT_ETL_MAX_TOOL_CALLS": "7"}).etl.max_tool_calls, 7)

    def test_custom_model_is_used_for_every_level(self):
        model = ScriptedModel(route="etl", final_etl_text="ok")
        agent = self.agent(model, provider="google")  # provider is ignored when a custom model is given
        agent.run("extract users")
        self.assertTrue(model.prompts)

    def test_package_import_does_not_load_provider_packages(self):
        code = ("import sys, datavyn; "
                "bad=[m for m in sys.modules if m.split('.')[0] in "
                "('langchain_openai','langchain_anthropic','langchain_google_genai','fastapi','uvicorn')]; "
                "print(bad)")
        import subprocess
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=str(self.tmp), env={"PYTHONPATH": str(PROJECT_ROOT / "src"),
                                                     "PATH": os.environ.get("PATH", "")})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


# ----------------------------------------------------------------------------------------
# ETL tool-call limit
# ----------------------------------------------------------------------------------------

class ToolCallLimitTests(PublicTestCase):

    def test_exceeding_the_limit_returns_structured_failure(self):
        out = str(self.tmp / "e")
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, f"c{i}", out) for i in range(10)],
                              final_etl_text="all done")
        with mock.patch("datavyn.utils.safe_http._send_request") as get:
            result = self.agent(model, max_tool_calls=2).etl.run("extract users")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "tool_limit_exceeded")
        self.assertIn("limit", result.error)
        self.assertNotIn("all done", result.message)            # the stop message, not the model's claim
        self.assertEqual(len(result.operations), 1)
        get.assert_not_called()                                  # private address refused, nothing fetched

    def test_limit_stops_further_tool_runs(self):
        out = str(self.tmp / "e")
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, f"c{i}", out) for i in range(10)])
        result = self.agent(model, max_tool_calls=3).etl.run("extract users")
        self.assertEqual(result.status, "tool_limit_exceeded")
        # 3 rounds ran; the 4th request was the one that tripped the limit: 4 LLM tool turns in total.
        tool_prompts = [p for p in model.prompts if "You are a Python Data Analyst" in str(p)]
        self.assertEqual(len(tool_prompts), 4)
        self.assertEqual(len(model.tool_turns), 10 - 4)

    def test_limit_applies_through_the_routed_path_too(self):
        out = str(self.tmp / "e")
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, f"c{i}", out) for i in range(5)])
        result = self.agent(model, max_tool_calls=1).run("extract users")
        self.assertEqual(result.status, "tool_limit_exceeded")

    def test_request_within_limit_is_not_affected(self):
        out = str(self.tmp / "e")
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PRIVATE_URL, "c1", out)], final_etl_text="x")
        result = self.agent(model, max_tool_calls=2).etl.run("extract users")
        self.assertEqual(result.status, "etl_failed")   # a normal failed operation, not a limit stop

    def test_successful_extraction_within_limit(self):
        out = str(self.tmp / "e")
        model = ScriptedModel(route="etl", tool_turns=[extract_call(PUBLIC_URL, "c1", out)], final_etl_text="saved")
        with mock.patch("datavyn.utils.safe_http._send_request",
                        return_value=FakeResponse([{"id": 1}, {"id": 2}])):
            result = self.agent(model, max_tool_calls=2).etl.run("extract users")
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.operations[0].record_count, 2)


# ----------------------------------------------------------------------------------------
# Schema retrieval failures and sensitive errors
# ----------------------------------------------------------------------------------------

class SchemaFailureTests(PublicTestCase):

    def test_schema_failure_is_structured_and_hides_raw_error_from_llm(self):
        self.conn.schema_error = psycopg2.OperationalError(
            f"FATAL: password authentication failed for user reader at {DB_PASSWORD}")
        model = ScriptedModel(route="sql", text_replies=["how many users", "SELECT 1"])
        result = self.agent(model, database=database()).sql.run("how many users")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "schema_error")
        self.assertEqual(result.error, "schema_error")
        # Nothing about the database error reached the model or the result.
        combined = " ".join(str(p) for p in model.prompts) + result.message + json.dumps(
            result.model_dump(), default=str)
        self.assertNotIn(DB_PASSWORD, combined)
        self.assertNotIn("password authentication", combined)
        self.assertNotIn("reader", result.message)
        self.assertEqual(len(model.prompts), 1)  # only curation ran: no SQL was generated

    def test_schema_failure_logs_the_class_only(self):
        self.conn.schema_error = psycopg2.OperationalError(f"secret detail {DB_PASSWORD}")
        with self.assertLogs("datavyn.utils.database", level="ERROR") as logs:
            self.agent(ScriptedModel(route="sql", text_replies=["q", "SELECT 1"]),
                       database=database()).sql.run("how many users")
        joined = "\n".join(logs.output)
        self.assertIn("OperationalError", joined)
        self.assertNotIn(DB_PASSWORD, joined)
        self.assertNotIn("secret detail", joined)

    def test_schema_unavailable_error_carries_no_driver_text(self):
        error = SchemaUnavailableError()
        self.assertNotIn("password", str(error))
        self.assertIsNone(error.__cause__)


# ----------------------------------------------------------------------------------------
# Credentials are never shown in reprs or errors
# ----------------------------------------------------------------------------------------

class RedactionTests(PublicTestCase):

    def test_reprs_hide_api_key_and_database_password(self):
        agent = DataAgent(provider="openai", model="m", api_key=SECRET_KEY, database=database(), data_dir=self.tmp)
        for text in (repr(agent), repr(agent.settings), repr(agent.settings.llm), repr(agent.settings.database),
                     str(agent.settings)):
            self.assertNotIn(SECRET_KEY, text)
            self.assertNotIn(DB_PASSWORD, text)
        self.assertIn("provider='openai'", repr(agent))

    def test_configuration_error_does_not_contain_the_key(self):
        agent = DataAgent(provider="openai", api_key=SECRET_KEY, data_dir=self.tmp)
        with self.assertRaises(LLMConfigurationError) as ctx:
            agent.run("how many users")
        self.assertNotIn(SECRET_KEY, str(ctx.exception))

    def test_failed_sql_message_does_not_contain_database_password(self):
        self.mock_connect.side_effect = psycopg2.OperationalError(f"could not connect with {DB_PASSWORD}")
        result = self.agent(ScriptedModel(route="sql", text_replies=["q"]),
                            database=database()).sql.run("how many users")
        self.assertEqual(result.status, "connection_error")
        self.assertNotIn(DB_PASSWORD, json.dumps(result.model_dump(), default=str))


class ApiErrorRedactionTests(unittest.TestCase):
    """A provider error that echoes a key must not reach the logs or the HTTP response."""

    def test_chat_500_logs_type_only_and_hides_the_message(self):
        from fastapi.testclient import TestClient
        import datavyn.api.main_api as main_api
        agent = mock.MagicMock()
        agent.invoke.side_effect = RuntimeError(f"Incorrect API key provided: {SECRET_KEY}")
        env = mock.patch.dict(os.environ, {"APP_API_KEY": "test-api-key"})
        env.start()
        self.addCleanup(env.stop)
        with mock.patch.object(main_api, "get_agent", return_value=agent), \
                mock.patch.object(main_api, "_limiter", main_api._SlidingWindowLimiter(1000)), \
                self.assertLogs("datavyn.api", level="ERROR") as logs:
            response = TestClient(main_api.app).post("/chat", json={"message": "q"},
                                                     headers={"X-API-Key": "test-api-key"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(SECRET_KEY, response.text)
        joined = "\n".join(logs.output)
        self.assertIn("RuntimeError", joined)
        self.assertNotIn(SECRET_KEY, joined)


class ExportTests(unittest.TestCase):

    def test_public_names_are_exported(self):
        for name in ("DataAgent", "Settings", "LLMSettings", "DatabaseSettings", "RunResult", "SQLResult",
                     "ToolResult", "ETLSettings", "LLMConfigurationError", "settings_from_env", "load_env_file"):
            self.assertTrue(hasattr(datavyn, name), name)
            self.assertIn(name, datavyn.__all__)


class OfflineExampleTests(unittest.TestCase):
    """The documented offline example runs as written and reports the structured limit stop."""

    def test_offline_demo_runs_and_reports_tool_limit(self):
        import subprocess
        script = PROJECT_ROOT / "examples" / "offline_demo.py"
        out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120,
                             env={"PYTHONPATH": str(PROJECT_ROOT / "src"), "PATH": os.environ.get("PATH", "")})
        self.assertEqual(out.returncode, 1, out.stderr)
        payload = json.loads(out.stdout)
        self.assertEqual(payload["status"], "tool_limit_exceeded")
        self.assertFalse(payload["success"])


if __name__ == "__main__":
    unittest.main()
