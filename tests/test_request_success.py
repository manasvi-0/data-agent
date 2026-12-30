"""
Request-level success regression tests.

Covers: successful extraction, failed extraction, failed-then-successful retry,
successful extraction followed by a failed transformation, and independence of
requests (no stale state). Tool calls run through the real ETL tool_node; HTTP
is mocked, output goes to a temp directory, and no LLM is called.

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
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ["APP_API_KEY"] = "test-api-key"

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from datavyn.models.results import build_run_result  # noqa: E402
from datavyn.models.schema import ETLAgentSchema  # noqa: E402
from datavyn.utils.tool_result import ToolResult, latest_results, request_succeeded  # noqa: E402

PUBLIC_URL = "https://8.8.8.8/users"          # IP literal: no DNS lookup
PRIVATE_URL = "http://127.0.0.1:8080/users"   # refused by the SSRF guard before any request
USERS = [{"id": 1, "name": "Leanne Graham"}, {"id": 2, "name": "Ervin Howell"}]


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


def ok(operation="extract", count=2):
    return ToolResult(operation=operation, success=True, message="ok",
                      output_path="data/x.csv", record_count=count).to_json()


def fail(operation="extract", error="boom"):
    return ToolResult(operation=operation, success=False, message=f"Failed: {error}", error=error).to_json()


def tool_msg(content, call_id):
    return ToolMessage(content=content, tool_call_id=call_id)


def tool_call_msg(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class RequestSuccessRuleTests(unittest.TestCase):
    """Pure logic: which messages decide the final flag."""

    def test_1_successful_extraction(self):
        messages = [HumanMessage(content="extract"), tool_call_msg("extract_load_tool", {}, "1"),
                    tool_msg(ok(), "1"), AIMessage(content="Done: 2 rows.")]
        self.assertTrue(request_succeeded(messages, "etl"))

    def test_2_failed_extraction(self):
        messages = [HumanMessage(content="extract"), tool_call_msg("extract_load_tool", {}, "1"),
                    tool_msg(fail(), "1"), AIMessage(content="It failed.")]
        self.assertFalse(request_succeeded(messages, "etl"))

    def test_3_failed_then_successful_retry_is_success(self):
        messages = [tool_msg(fail(error="HTTPError"), "1"), AIMessage(content="retrying"),
                    tool_msg(ok(), "2"), AIMessage(content="Saved 2 rows.")]
        self.assertTrue(request_succeeded(messages, "etl"))

    def test_4_success_then_failed_transform_is_failure(self):
        messages = [tool_msg(ok("extract"), "1"), tool_msg(fail("transform", "bad column"), "2")]
        self.assertFalse(request_succeeded(messages, "etl"))

    def test_4b_failed_transform_then_successful_retry_is_success(self):
        messages = [tool_msg(ok("extract"), "1"), tool_msg(fail("transform"), "2"),
                    tool_msg(ok("transform"), "3")]
        self.assertTrue(request_succeeded(messages, "etl"))

    def test_etl_route_with_no_tool_run_is_not_success(self):
        self.assertFalse(request_succeeded([AIMessage(content="I can't do that.")], "etl"))

    def test_duplicated_history_does_not_change_outcome(self):
        block = [tool_msg(fail(), "1"), tool_msg(ok(), "2")]
        self.assertTrue(request_succeeded(block + block, "etl"))

    def test_latest_result_per_operation(self):
        results = latest_results([tool_msg(ok("extract"), "1"), tool_msg(fail("transform"), "2")])
        self.assertEqual(set(results), {"extract", "transform"})
        self.assertFalse(results["transform"].success)

    def test_unparseable_tool_output_is_ignored(self):
        self.assertFalse(request_succeeded([tool_msg("some legacy text", "1")], "etl"))

    def test_sql_route_not_affected_by_etl_rules(self):
        self.assertTrue(request_succeeded([AIMessage(content="There are 10 users.")], "sql"))


class ToolNodeFlowTests(unittest.TestCase):
    """Drive the real ETL tool_node (no LLM) and then apply the success rule."""

    def setUp(self):
        from datavyn.agents.etl_analyst import make_tools, run_tool_calls
        from datavyn.config import Settings
        self.run_tool_calls = run_tool_calls
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.tools = make_tools(Settings(data_dir=self.tmp))
        self.out = str(self.tmp / "extract")

    def run_tool(self, messages):
        # run_tool_calls returns only the new ToolMessages; the node appends them.
        return messages + self.run_tool_calls(ETLAgentSchema(messages=messages), self.tools)

    def test_3_failed_then_successful_retry_through_tool_node(self):
        first = tool_call_msg("extract_load_tool", {"url": PRIVATE_URL, "output_folder": self.out, "format": "csv"}, "c1")
        messages = self.run_tool([first])
        second = tool_call_msg("extract_load_tool", {"url": PUBLIC_URL, "output_folder": self.out, "format": "csv"}, "c2")
        with mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(USERS)):
            messages = self.run_tool(messages + [second])

        results = latest_results(messages)
        self.assertFalse(json.loads(messages[1].content)["success"])  # the first attempt really failed
        self.assertTrue(results["extract"].success)
        self.assertEqual(results["extract"].record_count, 2)
        self.assertTrue(request_succeeded(messages, "etl"))
        self.assertEqual(len(list((self.tmp / "extract").glob("extracted_data_*.csv"))), 1)

    def test_2_failed_extraction_through_tool_node(self):
        call = tool_call_msg("extract_load_tool", {"url": PRIVATE_URL, "output_folder": self.out, "format": "csv"}, "c1")
        messages = self.run_tool([call])
        self.assertFalse(request_succeeded(messages, "etl"))
        self.assertEqual(list((self.tmp / "extract").glob("extracted_data*")), [])

    def test_4_successful_extraction_then_failed_transform(self):
        extract = tool_call_msg("extract_load_tool", {"url": PUBLIC_URL, "output_folder": self.out, "format": "csv"}, "c1")
        with mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(USERS)):
            messages = self.run_tool([extract])
        # Transform input does not exist: fails before any LLM call is made.
        transform = tool_call_msg("transform_load_tool", {
            "input_file_path": str(self.tmp / "missing.csv"), "output_folder": self.out,
            "output_format": "csv", "user_question": "keep rows"}, "c2")
        messages = self.run_tool(messages + [transform])

        results = latest_results(messages)
        self.assertTrue(results["extract"].success)
        self.assertFalse(results["transform"].success)
        self.assertIsNotNone(results["transform"].error)
        self.assertFalse(request_succeeded(messages, "etl"))


class ChatIndependenceTests(unittest.TestCase):
    """Each /chat call gets a fresh graph input; one request must not affect another."""

    def setUp(self):
        from fastapi.testclient import TestClient
        import datavyn.api.main_api as main_api
        self.client = TestClient(main_api.app)
        self.agent = mock.MagicMock()
        for patch in (
            mock.patch.object(main_api, "get_agent", return_value=self.agent),
            mock.patch.object(main_api, "_limiter", main_api._SlidingWindowLimiter(1000)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def chat(self, text, messages):
        self.agent.invoke.return_value = {
            "messages": messages,
            "route_response": "etl",
            "result": build_run_result(messages, "etl"),
        }
        return self.client.post("/chat", json={"message": text},
                                headers={"X-API-Key": "test-api-key"}).json()

    def test_5_failed_request_does_not_contaminate_next_request(self):
        first = self.chat("extract users", [tool_msg(fail(), "1"), AIMessage(content="failed")])
        second = self.chat("extract users again", [tool_msg(ok(), "2"), AIMessage(content="saved")])
        self.assertFalse(first["success"])
        self.assertTrue(second["success"])

    def test_5_successful_request_does_not_hide_next_failure(self):
        self.chat("extract users", [tool_msg(ok(), "1")])
        later = self.chat("extract again", [tool_msg(fail(), "2")])
        self.assertFalse(later["success"])

    def test_5_each_request_starts_with_only_its_own_message(self):
        self.chat("first question", [AIMessage(content="ok")])
        self.chat("second question", [AIMessage(content="ok")])
        sent = [call.args[0]["messages"] for call in self.agent.invoke.call_args_list]
        self.assertEqual([len(m) for m in sent], [1, 1])
        self.assertEqual([m[0].content for m in sent], ["first question", "second question"])

    def test_reported_case_fail_then_success_reports_success_true(self):
        body = self.chat("extract users from the API", [
            tool_msg(fail(error="HTTPError"), "1"),
            tool_msg(ok(count=10), "2"),
            AIMessage(content="The data was extracted and saved as CSV (10 rows)."),
        ])
        self.assertTrue(body["success"])
        self.assertEqual(body["route"], "etl")


if __name__ == "__main__":
    unittest.main()
