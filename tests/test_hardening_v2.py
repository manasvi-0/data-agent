"""
Regression tests for the final release fixes:
  * standard JSON and JSON Lines reading, with round trips
  * per-round and total tool-call limits (refused rounds run no tool)
  * the 8 KB request-body limit, for declared and chunked bodies (HTTP 413)
  * SQL identifier validation for quoted identifiers and excluded columns

Offline only: scripted model, fake database connection, mocked ETL extraction.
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

import pandas as pd  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from datavyn import DatabaseSettings, DataAgent, LLMConfigurationError, LLMSettings, Settings  # noqa: E402
from datavyn.config import ETLSettings, PrivacySettings, settings_from_env  # noqa: E402
from datavyn.models.results import SQLResult, build_run_result  # noqa: E402
from datavyn.models.schema import TransformSpec, TransformStep  # noqa: E402
from datavyn.utils.etl_tools import ETLTools  # noqa: E402
from datavyn.utils.sql_guard import (  # noqa: E402
    UnsafeSQLError, referenced_identifiers, validate_readonly_select,
)
from datavyn.utils.tool_result import ToolResult  # noqa: E402
from fakes import FakeConnection, ScriptedModel  # noqa: E402


# ----------------------------------------------------------------------------- JSON / JSON Lines

class JsonReadTests(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.tools = ETLTools(data_dir=self.tmp)

    def test_standard_json_array_is_read(self):
        path = self.tmp / "array.json"
        path.write_text(json.dumps([{"id": 1, "city": "Oslo"}, {"id": 2, "city": "Lima"}]), encoding="utf-8")
        df = self.tools._read_table(path)
        self.assertEqual(list(df["city"]), ["Oslo", "Lima"])

    def test_json_lines_is_read_from_a_json_file(self):
        path = self.tmp / "lines.json"
        path.write_text('{"id": 1, "city": "Oslo"}\n{"id": 2, "city": "Lima"}\n', encoding="utf-8")
        df = self.tools._read_table(path)
        self.assertEqual(list(df["id"]), [1, 2])

    def test_json_lines_is_read_from_a_jsonl_file(self):
        path = self.tmp / "lines.jsonl"
        path.write_text('{"id": 1}\n{"id": 2}\n{"id": 3}\n', encoding="utf-8")
        self.assertEqual(len(self.tools._read_table(path)), 3)

    def test_a_file_that_is_neither_format_is_a_clear_error(self):
        path = self.tmp / "broken.json"
        path.write_text('{"id": 1} this is not json', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "neither a JSON document nor JSON Lines"):
            self.tools._read_table(path)

    def test_extract_style_json_lines_output_round_trips_through_transform_reader(self):
        # extract_load writes JSON Lines with orient="records", lines=True. Its own output must be readable.
        frame = pd.DataFrame([{"id": 1, "city": "Oslo"}, {"id": 2, "city": "Lima"}])
        path = self.tmp / "extracted.json"
        frame.to_json(path, orient="records", lines=True)
        back = self.tools._read_table(path)
        self.assertEqual(back.to_dict(orient="records"), frame.to_dict(orient="records"))

    def test_transform_json_output_round_trips_through_transform_reader(self):
        source = self.tmp / "people.csv"
        source.write_text("id,city\n1,Oslo\n2,Lima\n3,Oslo\n", encoding="utf-8")
        spec = TransformSpec(steps=[TransformStep(operation="select_columns", columns=["id", "city"]),
                                    TransformStep(operation="limit_rows", limit=2)])
        result = self.tools.transform_file(str(source), str(self.tmp / "out"), "json", spec)
        self.assertTrue(result.success, result.error)
        written = Path(result.output_path)
        if not written.is_absolute():
            written = next((self.tmp / "out").glob("transformed_data_*.json"))
        back = self.tools._read_table(written)
        self.assertEqual(len(back), 2)
        self.assertEqual(list(back.columns), ["id", "city"])

    def test_output_formats_are_unchanged(self):
        from datavyn.utils import etl_tools
        self.assertEqual(etl_tools.EXTRACT_FORMATS, ("csv", "json", "parquet"))
        self.assertEqual(etl_tools.TRANSFORM_FORMATS, ("csv", "json"))


# ----------------------------------------------------------------------------- tool-call limits

def tool_turn(call_count, prefix="c"):
    return AIMessage(content="", tool_calls=[
        {"name": "extract_load_tool",
         "args": {"url": "https://api.example.org/data", "output_folder": "out", "format": "csv"},
         "id": f"{prefix}{i}"} for i in range(call_count)])


OK_RESULT = ToolResult(operation="extract", success=True, message="ok", output_path="x.csv", record_count=1)


class ToolCallLimitTests(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        patcher = mock.patch("datavyn.utils.etl_tools.ETLTools.extract_load", return_value=OK_RESULT)
        self.extract = patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, turns, **limits):
        settings = Settings(llm=LLMSettings(), data_dir=self.tmp, etl=ETLSettings(**limits))
        model = ScriptedModel(tool_turns=turns, final_etl_text="done")
        return DataAgent(settings, custom_model=model).etl.run("extract the data")

    def test_default_limits_are_five_per_round_and_ten_in_total(self):
        etl = ETLSettings()
        self.assertEqual((etl.max_tool_calls, etl.max_tool_calls_per_round, etl.max_total_tool_calls), (10, 5, 10))

    def test_too_many_calls_in_one_round_runs_none_of_them(self):
        result = self.run_with([tool_turn(6)])
        self.assertEqual(result.status, "tool_limit_exceeded")
        self.assertFalse(result.success)
        self.assertIn("per round", result.error)
        self.assertEqual(self.extract.call_count, 0)

    def test_calls_within_the_per_round_limit_run(self):
        result = self.run_with([tool_turn(5)])
        self.assertTrue(result.success)
        self.assertEqual(self.extract.call_count, 5)

    def test_total_limit_refuses_the_round_that_would_exceed_it(self):
        # Two rounds of 5 (10 calls, allowed). A third round of 1 would make 11 in total: refused, not run.
        result = self.run_with([tool_turn(5, "a"), tool_turn(5, "b"), tool_turn(1, "c")])
        self.assertEqual(result.status, "tool_limit_exceeded")
        self.assertIn("in total", result.error)
        self.assertEqual(self.extract.call_count, 10)

    def test_round_limit_still_applies(self):
        result = self.run_with([tool_turn(1, "a"), tool_turn(1, "b"), tool_turn(1, "c")], max_tool_calls=2)
        self.assertEqual(result.status, "tool_limit_exceeded")
        self.assertIn("round", result.error)
        self.assertEqual(self.extract.call_count, 2)

    def test_configured_per_round_and_total_limits_are_used(self):
        result = self.run_with([tool_turn(3)], max_tool_calls_per_round=2)
        self.assertEqual(result.status, "tool_limit_exceeded")
        self.assertEqual(self.extract.call_count, 0)

    def test_environment_variables_configure_the_new_limits(self):
        etl = settings_from_env({"DATA_AGENT_ETL_MAX_TOOL_CALLS_PER_ROUND": "3",
                                 "DATA_AGENT_ETL_MAX_TOTAL_TOOL_CALLS": "7"}).etl
        self.assertEqual((etl.max_tool_calls_per_round, etl.max_total_tool_calls), (3, 7))

    def test_invalid_limit_values_are_configuration_errors(self):
        for env in ({"DATA_AGENT_ETL_MAX_TOOL_CALLS_PER_ROUND": "0"},
                    {"DATA_AGENT_ETL_MAX_TOTAL_TOOL_CALLS": "many"}):
            with self.subTest(env=env):
                with self.assertRaises(LLMConfigurationError):
                    settings_from_env(env)


# ----------------------------------------------------------------------------- request body limit

class BodyLimitTests(unittest.TestCase):

    def setUp(self):
        from fastapi.testclient import TestClient
        import datavyn.api.main_api as main_api
        self.main_api = main_api
        self.client = TestClient(main_api.app)
        self.headers = {"X-API-Key": "test-api-key", "Content-Type": "application/json"}
        answer = [AIMessage(content="ok")]
        result = build_run_result(answer, "sql", SQLResult(status="success", row_count=1, rows=[(1,)]))
        patcher = mock.patch.object(main_api, "get_agent", return_value=mock.MagicMock(invoke=mock.MagicMock(
            return_value={"messages": answer, "route_response": "sql", "result": result})))
        patcher.start()
        self.addCleanup(patcher.stop)
        limiter = mock.patch.object(main_api, "_limiter", main_api._SlidingWindowLimiter(1000))
        limiter.start()
        self.addCleanup(limiter.stop)

    def test_declared_body_over_the_limit_is_413(self):
        body = json.dumps({"message": "a" * 9000}).encode()
        response = self.client.post("/chat", content=body, headers=self.headers)
        self.assertEqual(response.status_code, 413)

    def test_chunked_body_over_the_limit_is_413_without_content_length(self):
        def chunks():
            for _ in range(10):
                yield b"x" * 1024          # 10 KB in total, sent with no Content-Length

        response = self.client.post("/chat", content=chunks(), headers=self.headers)
        self.assertEqual(response.status_code, 413)
        self.assertNotIn("content-length", {k.lower() for k in response.request.headers})

    def test_small_chunked_body_is_not_refused_for_size(self):
        def chunks():
            yield b'{"message": '
            yield b'"hello"}'

        response = self.client.post("/chat", content=chunks(), headers=self.headers)
        self.assertNotEqual(response.status_code, 413)

    def test_body_at_the_limit_is_not_refused_for_size(self):
        body = b" " * (self.main_api.MAX_BODY_BYTES - 40) + json.dumps({"message": "hi"}).encode()
        self.assertLessEqual(len(body), self.main_api.MAX_BODY_BYTES)
        response = self.client.post("/chat", content=body, headers=self.headers)
        self.assertNotEqual(response.status_code, 413)


# ----------------------------------------------------------------------------- SQL identifiers

class QuotedIdentifierTests(unittest.TestCase):

    def test_quoted_function_name_for_a_forbidden_function_is_rejected(self):
        for query in ('SELECT "pg_sleep"(10)', 'SELECT "dblink"(\'x\', \'y\')', 'SELECT "DROP" FROM users'):
            with self.subTest(query=query):
                with self.assertRaises(UnsafeSQLError):
                    validate_readonly_select(query)

    def test_empty_quoted_identifier_is_rejected(self):
        with self.assertRaises(UnsafeSQLError):
            validate_readonly_select('SELECT "" FROM users')

    def test_legitimate_quoted_identifiers_are_preserved(self):
        for query in (
            'SELECT "Order Date", "Delete Reason" FROM sales',
            'SELECT u.id, "Full Name" FROM users u WHERE u.created_at > \'2024-01-01\' LIMIT 5',
            'SELECT "user" FROM accounts',
            'SELECT id FROM users WHERE note = \'DROP TABLE x\'',
        ):
            with self.subTest(query=query):
                self.assertEqual(validate_readonly_select(query).strip(), query.strip())

    def test_quoted_name_matching_is_case_insensitive_for_excluded_columns(self):
        self.assertIn("email", referenced_identifiers('SELECT "EMAIL" FROM users'))
        self.assertIn("email", referenced_identifiers('SELECT "Email" FROM users'))

    def test_excluded_name_in_a_string_literal_is_not_a_reference(self):
        self.assertNotIn("email", referenced_identifiers("SELECT id FROM users WHERE note = 'email'"))

    def test_excluded_name_in_a_comment_is_not_a_reference(self):
        self.assertNotIn("email", referenced_identifiers("SELECT id FROM users -- email"))

    def test_unicode_names_are_not_split_into_ascii_fragments(self):
        names = referenced_identifiers("SELECT \u00e9mail FROM users")
        self.assertIn("\u00e9mail", names)
        self.assertNotIn("mail", names)


class ExcludedColumnQuotedTests(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        patcher = mock.patch("datavyn.utils.database.psycopg2.connect")
        self.connect = patcher.start()
        self.addCleanup(patcher.stop)
        self.conn = FakeConnection(rows=[(1, "a@example.com")], columns=["id", "email"])
        self.connect.return_value = self.conn

    def run_sql(self, query, excluded=("email",)):
        settings = Settings(
            llm=LLMSettings(), data_dir=self.tmp,
            database=DatabaseSettings(host="db.invalid", port=5432, dbname="analytics", user="reader",
                                      password="unused-test-password"),
            privacy=PrivacySettings(excluded_columns=excluded))
        model = ScriptedModel(text_replies=["q", query, "done"])
        return DataAgent(settings, custom_model=model).sql.run("question")

    def test_quoted_excluded_column_is_rejected_before_execution(self):
        result = self.run_sql('SELECT "email" FROM users')
        self.assertEqual(result.status, "rejected")
        self.assertFalse(any("email" in str(q).lower() for q in self.conn.executed))

    def test_mixed_case_quoted_excluded_column_is_rejected(self):
        result = self.run_sql('SELECT "EMAIL" FROM users')
        self.assertEqual(result.status, "rejected")

    def test_excluded_name_in_a_value_does_not_block_the_query(self):
        result = self.run_sql("SELECT id FROM users WHERE note = 'email'")
        self.assertTrue(result.success)


if __name__ == "__main__":
    unittest.main()
