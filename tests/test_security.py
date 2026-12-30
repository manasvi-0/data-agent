"""
Offline security tests. No OpenAI calls, no network, no database writes.

Run from the project root:
    .venv/bin/python -B -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Dummy values so imports succeed. ChatOpenAI only needs a key at construction;
# no request is sent. APP_API_KEY is forced so API tests are deterministic.
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ["APP_API_KEY"] = "test-api-key"

import psycopg2  # noqa: E402
import pandas as pd  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from datavyn.models.results import SQLResult, build_run_result  # noqa: E402
from datavyn.models.schema import TransformSpec  # noqa: E402
from datavyn.config import get_db_config  # noqa: E402
from datavyn.utils.etl_tools import ETLTools  # noqa: E402
from datavyn.utils.security import (  # noqa: E402
    UnsafePathError,
    UnsafeURLError,
    resolve_data_path,
    validate_public_http_url,
)
from datavyn.utils.sql_guard import UnsafeSQLError, validate_readonly_select  # noqa: E402
from datavyn.utils.transform_ops import apply_transform_spec  # noqa: E402


class SQLGuardTests(unittest.TestCase):

    ALLOWED = [
        "SELECT payment_method, COUNT(*) FROM payments GROUP BY 1 LIMIT 10",
        "SELECT comment FROM ratings LIMIT 5;",          # 'comment' is a real column
        "WITH x AS (SELECT 1 AS a) SELECT * FROM x",
        "```sql\nSELECT * FROM users LIMIT 3\n```",
        "SELECT 'DROP TABLE users; --' AS s FROM users LIMIT 1",  # keyword inside a literal
        "SELECT 1 /* DELETE */ FROM users LIMIT 1",               # keyword inside a comment
        'SELECT "status" FROM rides LIMIT 2',
    ]

    DENIED = [
        "DELETE FROM users",
        "DROP TABLE users",
        "SELECT 1; DROP TABLE users",
        "SELECT * INTO newt FROM users",
        "WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d",
        "SELECT * FROM users FOR UPDATE",
        "SELECT pg_sleep(100)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT dblink('x', 'DROP TABLE users')",
        "SELECT E'\\'; DROP TABLE x; --'",
        "SELECT $$; DROP TABLE x$$",
        "SELECT 'unterminated FROM users",
        "SELECT 1 /* unterminated",
        "SET ROLE postgres",
        "COPY users TO '/tmp/x'",
        "EXPLAIN ANALYZE SELECT 1",
        "SELECT 1 -- ok\n; DROP TABLE users",
        "",
        "   ",
        None,
    ]

    def test_allowed_queries_pass(self):
        for query in self.ALLOWED:
            with self.subTest(query=query):
                validate_readonly_select(query)

    def test_unsafe_queries_rejected(self):
        for query in self.DENIED:
            with self.subTest(query=query):
                with self.assertRaises(UnsafeSQLError):
                    validate_readonly_select(query)

    def test_oversized_query_rejected(self):
        with self.assertRaises(UnsafeSQLError):
            validate_readonly_select("SELECT " + "1," * 5000 + "1")


class DatabaseConfigTests(unittest.TestCase):

    def test_missing_variables_are_named_but_not_valued(self):
        env = {"host": "localhost", "user": "u", "password": "SUPER-SECRET-VALUE"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                get_db_config()
        message = str(ctx.exception)
        self.assertIn("database", message)
        self.assertNotIn("SUPER-SECRET-VALUE", message)
        self.assertNotIn("localhost", message)

    def test_valid_config_is_built_from_environment(self):
        env = {"host": "db.internal", "port": "6543", "database": "d", "user": "u", "password": "p"}
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = get_db_config()
        self.assertEqual(cfg, {"host": "db.internal", "port": 6543, "dbname": "d", "user": "u", "password": "p"})

    def test_invalid_port_rejected(self):
        env = {"host": "h", "port": "not-a-number", "database": "d", "user": "u", "password": "p"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError):
                get_db_config()


class TransformOpsTests(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "name": ["bulbasaur", "charmander", "ivysaur", "pikachu"],
            "id": [1, 4, 2, 25],
            "weight": [69, 85, 130, 60],
        })

    def run_steps(self, steps):
        return apply_transform_spec(self.df, TransformSpec(steps=steps))

    def test_contains_filter_matches_original_use_case(self):
        out = self.run_steps([{"operation": "filter_rows",
                               "condition": {"column": "name", "operator": "contains", "value": "saur"}}])
        self.assertEqual(list(out["name"]), ["bulbasaur", "ivysaur"])

    def test_numeric_filter_accepts_string_value_and_sorts(self):
        out = self.run_steps([
            {"operation": "filter_rows", "condition": {"column": "weight", "operator": "gt", "value": "70"}},
            {"operation": "sort_rows", "sort_by": "weight", "ascending": False},
            {"operation": "select_columns", "columns": ["name", "weight"]},
            {"operation": "limit_rows", "limit": 1},
        ])
        self.assertEqual(out.to_dict("records"), [{"name": "ivysaur", "weight": 130}])

    def test_rename_and_drop(self):
        out = self.run_steps([
            {"operation": "rename_columns", "renames": [{"old_name": "name", "new_name": "pokemon"}]},
            {"operation": "drop_columns", "columns": ["weight"]},
        ])
        self.assertEqual(list(out.columns), ["pokemon", "id"])

    def test_unknown_column_is_rejected_with_available_names(self):
        with self.assertRaises(ValueError) as ctx:
            self.run_steps([{"operation": "filter_rows",
                             "condition": {"column": "missing", "operator": "eq", "value": 1}}])
        self.assertIn("Available columns", str(ctx.exception))

    def test_unknown_operation_rejected_by_schema(self):
        with self.assertRaises(ValidationError):
            TransformSpec(steps=[{"operation": "exec_python"}])

    def test_too_many_steps_rejected_by_schema(self):
        with self.assertRaises(ValidationError):
            TransformSpec(steps=[{"operation": "dropna"}] * 11)

    def test_invalid_limit_rejected_by_schema(self):
        with self.assertRaises(ValidationError):
            TransformSpec(steps=[{"operation": "limit_rows", "limit": 0}])


class PathGuardTests(unittest.TestCase):

    def test_paths_inside_data_are_allowed(self):
        self.assertEqual(resolve_data_path("data/extract/extracted_data.csv").name, "extracted_data.csv")

    def test_paths_outside_data_are_blocked(self):
        for path in ["../../etc/passwd", "/etc/passwd", "data/../../secrets.txt",
                     str(PROJECT_ROOT / ".env"), "~/.ssh/id_rsa"]:
            with self.subTest(path=path):
                with self.assertRaises(UnsafePathError):
                    resolve_data_path(path)


class URLGuardTests(unittest.TestCase):

    def test_non_public_addresses_are_blocked(self):
        for url in ["http://127.0.0.1/x", "http://169.254.169.254/latest/meta-data",
                    "http://10.0.0.5/", "http://[::1]/", "http://[::ffff:127.0.0.1]/"]:
            with self.subTest(url=url):
                with self.assertRaises(UnsafeURLError):
                    validate_public_http_url(url)

    def test_non_http_schemes_are_blocked(self):
        for url in ["file:///etc/passwd", "ftp://8.8.8.8/x", "http:///nohost"]:
            with self.subTest(url=url):
                with self.assertRaises(UnsafeURLError):
                    validate_public_http_url(url)

    def test_public_address_is_allowed(self):
        self.assertEqual(validate_public_http_url("https://8.8.8.8/api"), "https://8.8.8.8/api")


class ETLToolSecurityTests(unittest.TestCase):

    def test_extract_refuses_private_url_without_network(self):
        result = ETLTools().extract_load("http://127.0.0.1:8080/", "data/extract", "csv")
        self.assertFalse(result.success)
        self.assertIn("Extraction refused", result.error)

    def test_extract_refuses_unsupported_format_before_network(self):
        with mock.patch("datavyn.utils.safe_http._send_request") as get:
            result = ETLTools().extract_load("https://8.8.8.8/", "data/extract", "exe")
        get.assert_not_called()
        self.assertFalse(result.success)
        self.assertIn("Unsupported format", result.error)

    def test_extract_refuses_output_outside_data(self):
        with mock.patch("datavyn.utils.safe_http._send_request") as get:
            result = ETLTools().extract_load("https://8.8.8.8/", "/tmp", "csv")
        get.assert_not_called()
        self.assertFalse(result.success)
        self.assertIn("Extraction refused", result.error)

    def test_response_size_cap_enforced(self):
        class FakeResponse:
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
                yield b"x" * (6 * 1024 * 1024)
                yield b"x" * (6 * 1024 * 1024)

        with self.assertRaises(ValueError):
            ETLTools._read_limited(FakeResponse())

    def test_transform_rejects_unsupported_output_format_and_outside_paths(self):
        spec = TransformSpec(steps=[{"operation": "dropna"}])
        result = ETLTools().transform_file("data/extract/extracted_data.csv", "data/transform", "parquet", spec)
        self.assertFalse(result.success)
        self.assertIn("Unsupported output format", result.error)
        result = ETLTools().transform_file("/etc/hosts", "data/transform", "csv", spec)
        self.assertFalse(result.success)
        self.assertIn("must be inside", result.error)


class ETLAgentNoExecTests(unittest.TestCase):

    def test_exec_method_removed(self):
        self.assertFalse(hasattr(ETLTools, "execute_code"))


class ChatEndpointTests(unittest.TestCase):

    def setUp(self):
        from fastapi.testclient import TestClient
        import datavyn.api.main_api as main_api

        self.main_api = main_api
        self.client = TestClient(main_api.app)
        self.headers = {"X-API-Key": "test-api-key"}
        answer = [AIMessage(content="Here is the answer.")]
        self.invoke = mock.MagicMock(return_value={
            "messages": answer,
            "route_response": "sql",
            "result": build_run_result(answer, "sql", SQLResult(status="success", row_count=1, rows=[(1,)])),
        })
        patcher = mock.patch.object(main_api, "get_agent", return_value=mock.MagicMock(invoke=self.invoke))
        patcher.start()
        self.addCleanup(patcher.stop)
        # Fresh limiter per test so rate limiting does not leak between tests.
        limiter = mock.patch.object(main_api, "_limiter", main_api._SlidingWindowLimiter(1000))
        limiter.start()
        self.addCleanup(limiter.stop)

    def post(self, body, headers=None):
        return self.client.post("/chat", json=body, headers=self.headers if headers is None else headers)

    def test_missing_key_rejected(self):
        response = self.post({"message": "hi"}, headers={})
        self.assertEqual(response.status_code, 401)
        self.invoke.assert_not_called()

    def test_wrong_key_rejected(self):
        response = self.post({"message": "hi"}, headers={"X-API-Key": "wrong"})
        self.assertEqual(response.status_code, 401)
        self.invoke.assert_not_called()

    def test_fails_closed_when_server_key_not_configured(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("APP_API_KEY", None)
            response = self.post({"message": "hi"})
        self.assertEqual(response.status_code, 503)
        self.invoke.assert_not_called()

    def test_valid_request_succeeds(self):
        response = self.post({"message": "How many users are there?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["message"], "Here is the answer.")
        self.assertEqual(response.json()["route"], "sql")

    def test_blank_message_rejected(self):
        self.assertEqual(self.post({"message": "   "}).status_code, 422)

    def test_control_characters_rejected(self):
        self.assertEqual(self.post({"message": "hi\x00there"}).status_code, 422)

    def test_too_long_message_rejected(self):
        self.assertEqual(self.post({"message": "a" * 2001}).status_code, 422)

    def test_unknown_fields_rejected(self):
        self.assertEqual(self.post({"message": "hi", "route_response": "etl"}).status_code, 422)

    def test_validation_error_does_not_echo_input(self):
        response = self.post({"message": "   "})
        self.assertNotIn("input", response.json()["detail"][0])

    def test_oversized_body_rejected(self):
        response = self.post({"message": "a" * 9000})
        self.assertEqual(response.status_code, 413)

    def test_rate_limit_enforced(self):
        limiter = self.main_api._SlidingWindowLimiter(2)
        with mock.patch.object(self.main_api, "_limiter", limiter):
            self.assertEqual(self.post({"message": "one"}).status_code, 200)
            self.assertEqual(self.post({"message": "two"}).status_code, 200)
            self.assertEqual(self.post({"message": "three"}).status_code, 429)

    def test_internal_errors_are_not_exposed(self):
        self.invoke.side_effect = RuntimeError("internal path /Users/secret/detail")
        response = self.post({"message": "hi"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("internal path", response.text)
        self.assertNotIn("/Users/secret", response.text)
        self.assertIn("request id", response.json()["detail"])


@unittest.skipUnless(os.environ.get("RUN_LIVE_DB_TESTS") == "1",
                     "Live DB test is opt-in: set RUN_LIVE_DB_TESTS=1 (read-only checks only).")
class LiveReadOnlySessionTests(unittest.TestCase):

    def test_session_rejects_writes_at_database_level(self):
        from datavyn.utils.database import DatabaseUtil
        db = DatabaseUtil(get_db_config())
        self.assertIsNotNone(db.connection, "database connection failed")
        cursor = db.connection.cursor()
        cursor.execute("SHOW transaction_read_only;")
        self.assertEqual(cursor.fetchone()[0], "on")
        with self.assertRaises(psycopg2.Error):
            cursor.execute("CREATE TEMP TABLE security_probe (x int);")
        db.connection.rollback()
        cursor.close()
        db.connection.close()


if __name__ == "__main__":
    unittest.main()
