"""
Phase 3 regression tests: message history, structured SQL results, the run-level
outcome, ETL retries through the full graph, API passthrough and model defaults.

Everything runs offline. The chat model is a scripted fake (tests/fakes.py),
psycopg2.connect is patched, and HTTP is mocked. No LLM or database is contacted.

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
import psycopg2.errors  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from datavyn.agents.orchestrator import build_datavyn  # noqa: E402
from datavyn.config import (  # noqa: E402
    DatabaseSettings, LLMConfigurationError, LLMSettings, Settings, settings_from_env,
)
from datavyn.models.results import RunResult, SQLResult, build_run_result  # noqa: E402
from datavyn.utils.tool_result import ToolResult  # noqa: E402
from fakes import FakeConnection, ScriptedModel  # noqa: E402

PUBLIC_URL = "https://8.8.8.8/users"          # IP literal: no DNS lookup
PRIVATE_URL = "http://127.0.0.1:8080/users"   # refused by the SSRF guard before any request
USERS = [{"id": 1, "name": "Leanne Graham"}, {"id": 2, "name": "Ervin Howell"}]
QUESTION_SQL = "How many users are there?"
QUESTION_ETL = "Extract the users from the public API"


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


def tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def types(messages):
    return [type(m).__name__ for m in messages]


class GraphTestCase(unittest.TestCase):
    """Common setup: a temp data folder, a patched psycopg2.connect, and helpers to run the graph."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.connect = mock.patch("datavyn.utils.database.psycopg2.connect")
        self.mock_connect = self.connect.start()
        self.addCleanup(self.connect.stop)
        self.conn = FakeConnection(rows=[(2,)], columns=["count"])
        self.mock_connect.return_value = self.conn

    def settings(self, model, with_database=True):
        database = DatabaseSettings(host="db.invalid", port=5432, dbname="analytics",
                                    user="reader", password="pw-not-printed") if with_database else None
        return Settings(llm=LLMSettings(custom_model=model), database=database, data_dir=self.tmp)

    def run_graph(self, model, question, **kwargs):
        graph = build_datavyn(self.settings(model, **kwargs))
        return graph.invoke({"messages": [HumanMessage(content=question)], "route_response": ""})


# ----------------------------------------------------------------------------------------
# 1. Duplicate messages and independent invocations
# ----------------------------------------------------------------------------------------

class DuplicateMessageTests(GraphTestCase):

    def test_etl_route_without_tool_calls_records_each_message_once(self):
        out = self.run_graph(ScriptedModel(route="etl", final_etl_text="Nothing to do."), QUESTION_ETL)
        self.assertEqual(types(out["messages"]), ["HumanMessage", "AIMessage"])
        self.assertEqual(out["messages"][0].content, QUESTION_ETL)

    def test_etl_tool_turns_are_recorded_once_each(self):
        model = ScriptedModel(route="etl", tool_turns=[
            tool_call("extract_load_tool", {"url": PRIVATE_URL, "output_folder": str(self.tmp / "e"),
                                            "format": "csv"}, "c1"),
            tool_call("extract_load_tool", {"url": PUBLIC_URL, "output_folder": str(self.tmp / "e"),
                                            "format": "csv"}, "c2"),
        ], final_etl_text="Saved 2 rows.")
        with mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(USERS)):
            out = self.run_graph(model, QUESTION_ETL)
        self.assertEqual(types(out["messages"]), [
            "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "ToolMessage", "AIMessage"])
        ids = [m.tool_call_id for m in out["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(ids, ["c1", "c2"])

    def test_sql_success_records_each_message_once(self):
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT count(*) FROM users", "There are 2."])
        out = self.run_graph(model, QUESTION_SQL)
        self.assertEqual(types(out["messages"]), ["HumanMessage", "HumanMessage", "AIMessage"])
        self.assertEqual(out["messages"][-1].content, "There are 2.")

    def test_sql_rejection_records_each_message_once(self):
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "DELETE FROM users"])
        out = self.run_graph(model, QUESTION_SQL)
        self.assertEqual(types(out["messages"]), ["HumanMessage", "HumanMessage", "AIMessage"])

    def test_independent_invocations_do_not_share_history(self):
        graph = build_datavyn(self.settings(ScriptedModel(route="etl", final_etl_text="ok")))
        first = graph.invoke({"messages": [HumanMessage(content="first question")], "route_response": ""})
        second = graph.invoke({"messages": [HumanMessage(content="second question")], "route_response": ""})
        self.assertEqual([m.content for m in first["messages"]], ["first question", "ok"])
        self.assertEqual([m.content for m in second["messages"]], ["second question", "ok"])


# ----------------------------------------------------------------------------------------
# 2. SQL results: success, empty, rejected, connection and execution failures
# ----------------------------------------------------------------------------------------

class SQLOutcomeTests(GraphTestCase):

    def test_successful_query_is_success(self):
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT count(*) AS count FROM users",
                                                         "There are 2 users."])
        result = self.run_graph(model, QUESTION_SQL)["result"]
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")
        self.assertIsNone(result.error)
        self.assertEqual(result.sql.row_count, 1)
        self.assertEqual(result.sql.columns, ["count"])
        self.assertEqual(result.message, "There are 2 users.")
        # The answer was written from the rows the database returned.
        self.assertIn("[(2,)]", model.prompts[-1])

    def test_empty_result_is_a_successful_answer_not_a_failure(self):
        self.conn.rows = []
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT id FROM users WHERE false",
                                                         "No users match."])
        result = self.run_graph(model, QUESTION_SQL)["result"]
        self.assertTrue(result.success)
        self.assertEqual(result.status, "empty")
        self.assertIsNone(result.error)
        self.assertEqual(result.sql.row_count, 0)
        self.assertEqual(result.message, "No users match.")

    def test_rejected_sql_is_failure_and_never_reaches_the_database(self):
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "DELETE FROM users"])
        result = self.run_graph(model, QUESTION_SQL)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "rejected")
        self.assertFalse(any("DELETE" in str(q) for q in self.conn.executed))
        self.assertIn("will not be executed", result.message)
        # Router, curation and generation prompts only: no final-answer prompt for a rejected query.
        self.assertEqual(len(model.prompts), 3)

    def test_connection_failure_is_reported_without_leaking_credentials(self):
        self.mock_connect.side_effect = psycopg2.OperationalError("password authentication failed for user reader")
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT 1"])
        result = self.run_graph(model, QUESTION_SQL)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "connection_error")
        self.assertEqual(result.sql.status, "connection_error")
        self.assertNotIn("reader", result.message)
        self.assertNotIn("password", result.message)
        self.assertNotIn("pw-not-printed", result.message)
        # Router and curation prompts only: no SQL was generated without a database.
        self.assertEqual(len(model.prompts), 2)

    def test_missing_database_configuration_is_a_connection_error(self):
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL])
        result = self.run_graph(model, QUESTION_SQL, with_database=False)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "connection_error")
        self.assertIn("No database is configured", result.message)

    def test_execution_error_is_failure_and_hides_raw_database_text(self):
        self.conn.execute_error = psycopg2.errors.UndefinedColumn('column "secret_col" does not exist')
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT secret_col FROM users"])
        result = self.run_graph(model, QUESTION_SQL)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "execution_error")
        self.assertEqual(result.error, "execution_error")
        self.assertIn("UndefinedColumn", result.message)
        self.assertNotIn("secret_col", result.message)
        self.assertNotIn("secret_col", json.dumps(result.model_dump(), default=str))

    def test_sql_graph_messages_end_with_the_failure_message(self):
        self.conn.execute_error = psycopg2.ProgrammingError("syntax error")
        model = ScriptedModel(route="sql", text_replies=[QUESTION_SQL, "SELECT"])
        out = self.run_graph(model, QUESTION_SQL)
        self.assertEqual(out["messages"][-1].content, out["result"].message)


class SQLResultModelTests(unittest.TestCase):

    def test_only_success_and_empty_count_as_success(self):
        for status in ("success", "empty"):
            self.assertTrue(SQLResult(status=status).succeeded, status)
        for status in ("rejected", "connection_error", "execution_error"):
            self.assertFalse(SQLResult(status=status).succeeded, status)


# ----------------------------------------------------------------------------------------
# 3. RunResult: outcome decided by the core, for SQL and ETL
# ----------------------------------------------------------------------------------------

class RunResultTests(unittest.TestCase):

    def test_empty_sql_result_is_success(self):
        result = build_run_result([AIMessage(content="None found.")], "sql", SQLResult(status="empty"))
        self.assertTrue(result.success)
        self.assertEqual(result.status, "empty")
        self.assertIsNone(result.error)

    def test_sql_route_without_sql_result_is_failure(self):
        result = build_run_result([AIMessage(content="Here you go.")], "sql", None)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "execution_error")

    def test_sql_failure_reports_error_code(self):
        result = build_run_result([AIMessage(content="no")], "sql",
                                  SQLResult(status="rejected", error="unsafe_sql", message="not a select"))
        self.assertFalse(result.success)
        self.assertEqual(result.error, "unsafe_sql")
        self.assertEqual(result.sql.status, "rejected")

    def test_etl_success_and_failure_statuses(self):
        ok = ToolResult(operation="extract", success=True, message="ok", record_count=2).to_json()
        bad = ToolResult(operation="transform", success=False, message="Failed: x", error="bad column").to_json()
        success = build_run_result([ToolMessage(content=ok, tool_call_id="1")], "etl")
        self.assertTrue(success.success)
        self.assertEqual(success.status, "success")
        self.assertEqual(success.operations[0].record_count, 2)

        failure = build_run_result([ToolMessage(content=ok, tool_call_id="1"), ToolMessage(content=bad, tool_call_id="2")], "etl")
        self.assertFalse(failure.success)
        self.assertEqual(failure.status, "etl_failed")
        self.assertEqual(failure.error, "bad column")

    def test_etl_without_any_operation_is_not_run(self):
        result = build_run_result([AIMessage(content="All done!")], "etl")
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_not_run")

    def test_llm_wording_does_not_change_etl_outcome(self):
        bad = ToolResult(operation="extract", success=False, message="Failed: x", error="HTTPError").to_json()
        result = build_run_result([ToolMessage(content=bad, tool_call_id="1"),
                                   AIMessage(content="Everything was saved successfully!")], "etl")
        self.assertFalse(result.success)
        self.assertEqual(result.message, "Everything was saved successfully!")

    def test_unrouted_request_is_failure(self):
        self.assertFalse(build_run_result([], None).success)

    def test_message_content_blocks_are_joined(self):
        blocks = [{"type": "text", "text": "There"}, {"type": "text", "text": "are 2."}]
        result = build_run_result([AIMessage(content=blocks)], "sql", SQLResult(status="success"))
        self.assertEqual(result.message, "There are 2.")

    def test_run_result_serialises(self):
        ok = ToolResult(operation="extract", success=True, message="ok", record_count=2)
        result = RunResult(route="etl", success=True, status="success", message="done", operations=[ok])
        payload = json.loads(result.model_dump_json())
        self.assertEqual(payload["operations"][0]["record_count"], 2)


# ----------------------------------------------------------------------------------------
# 4. ETL execution: retries and required operations, through the full graph
# ----------------------------------------------------------------------------------------

class ETLExecutionTests(GraphTestCase):

    def setUp(self):
        super().setUp()
        get = mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(USERS))
        self.get = get.start()
        self.addCleanup(get.stop)
        self.out = str(self.tmp / "extract")

    def extract(self, url, call_id):
        return tool_call("extract_load_tool", {"url": url, "output_folder": self.out, "format": "csv"}, call_id)

    def transform_missing_input(self, call_id):
        return tool_call("transform_load_tool", {
            "input_file_path": str(self.tmp / "missing.csv"), "output_folder": self.out,
            "output_format": "csv", "user_question": "keep rows"}, call_id)

    def test_failed_extraction_then_successful_retry_is_success(self):
        model = ScriptedModel(route="etl", tool_turns=[self.extract(PRIVATE_URL, "c1"),
                                                       self.extract(PUBLIC_URL, "c2")],
                              final_etl_text="Saved 2 rows.")
        out = self.run_graph(model, QUESTION_ETL)
        result = out["result"]
        self.assertTrue(result.success)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.operations[0].record_count, 2)
        self.assertEqual(result.message, "Saved 2 rows.")
        self.assertEqual(len([m for m in out["messages"] if isinstance(m, ToolMessage)]), 2)
        self.assertEqual(len(list((self.tmp / "extract").glob("extracted_data_*.csv"))), 1)
        self.get.assert_called_once()  # the private address was refused before any request

    def test_llm_claiming_success_after_failed_extraction_is_failure(self):
        model = ScriptedModel(route="etl", tool_turns=[self.extract(PRIVATE_URL, "c1")],
                              final_etl_text="Data extracted and saved successfully.")
        result = self.run_graph(model, QUESTION_ETL)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_failed")
        self.assertEqual(result.message, "Data extracted and saved successfully.")
        self.assertIsNotNone(result.error)

    def test_extraction_then_failed_transform_is_failure_even_if_llm_says_done(self):
        model = ScriptedModel(route="etl", tool_turns=[self.extract(PUBLIC_URL, "c1"),
                                                       self.transform_missing_input("c2")],
                              final_etl_text="Transformation complete.")
        result = self.run_graph(model, QUESTION_ETL)["result"]
        results = {op.operation: op for op in result.operations}
        self.assertTrue(results["extract"].success)
        self.assertFalse(results["transform"].success)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_failed")

    def test_etl_route_with_no_tool_call_is_not_success(self):
        result = self.run_graph(ScriptedModel(route="etl", final_etl_text="Done!"), QUESTION_ETL)["result"]
        self.assertFalse(result.success)
        self.assertEqual(result.status, "etl_not_run")
        self.get.assert_not_called()


# ----------------------------------------------------------------------------------------
# 5. API: serialises the framework result and nothing else
# ----------------------------------------------------------------------------------------

class ChatSerialisationTests(unittest.TestCase):

    def setUp(self):
        from fastapi.testclient import TestClient
        import datavyn.api.main_api as main_api
        self.client = TestClient(main_api.app)
        self.agent = mock.MagicMock()
        env = mock.patch.dict(os.environ, {"APP_API_KEY": "test-api-key"})
        env.start()
        self.addCleanup(env.stop)
        for patch in (
            mock.patch.object(main_api, "get_agent", return_value=self.agent),
            mock.patch.object(main_api, "_limiter", main_api._SlidingWindowLimiter(1000)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def chat(self, result):
        self.agent.invoke.return_value = {"messages": [AIMessage(content=result.message)],
                                          "route_response": result.route, "result": result}
        return self.client.post("/chat", json={"message": "question"},
                                headers={"X-API-Key": "test-api-key"})

    def test_empty_sql_result_is_reported_as_success(self):
        body = self.chat(build_run_result([AIMessage(content="No rows.")], "sql",
                                          SQLResult(status="empty"))).json()
        self.assertTrue(body["success"])
        self.assertEqual(body["status"], "empty")
        self.assertEqual(body["route"], "sql")
        self.assertEqual(body["message"], "No rows.")

    def test_rejected_sql_is_reported_as_failure(self):
        body = self.chat(build_run_result([AIMessage(content="Not allowed.")], "sql",
                                          SQLResult(status="rejected", error="unsafe_sql"))).json()
        self.assertFalse(body["success"])
        self.assertEqual(body["status"], "rejected")

    def test_api_does_not_recompute_success_from_messages(self):
        # The framework says failure; the message text says success. The API must report the framework's answer.
        result = RunResult(route="etl", success=False, status="etl_failed", message="Saved successfully!")
        body = self.chat(result).json()
        self.assertFalse(body["success"])
        self.assertEqual(body["message"], "Saved successfully!")

    def test_response_keeps_existing_keys(self):
        body = self.chat(build_run_result([AIMessage(content="ok")], "sql", SQLResult(status="success"))).json()
        self.assertEqual(set(body), {"success", "message", "route", "status"})


# ----------------------------------------------------------------------------------------
# 6. Model configuration: no hardcoded default model names
# ----------------------------------------------------------------------------------------

class ModelDefaultTests(unittest.TestCase):

    def test_openai_without_model_is_a_configuration_error(self):
        settings = settings_from_env({"DATA_AGENT_LLM_PROVIDER": "openai"})
        with self.assertRaisesRegex(LLMConfigurationError, "DATA_AGENT_LLM_MODEL"):
            settings.llm.model_for("high")

    def test_configured_model_is_used_for_every_level(self):
        settings = settings_from_env({"DATA_AGENT_LLM_MODEL": "my-model"})
        for level in ("low", "medium", "high"):
            self.assertEqual(settings.llm.model_for(level), "my-model")

    def test_legacy_default_constants_are_gone(self):
        import datavyn.config as config
        for name in ("DEFAULT_MODEL_LOW", "DEFAULT_MODEL_MEDIUM", "DEFAULT_MODEL_HIGH"):
            self.assertFalse(hasattr(config, name), name)

    def test_graph_builds_without_model_and_fails_clearly_on_request(self):
        settings = Settings(llm=LLMSettings(provider="openai", api_key="test-key-not-real"), data_dir=Path("."))
        graph = build_datavyn(settings)  # building does not need a model
        with self.assertRaisesRegex(LLMConfigurationError, "No model configured"):
            graph.invoke({"messages": [HumanMessage(content="hi")], "route_response": ""})


if __name__ == "__main__":
    unittest.main()
