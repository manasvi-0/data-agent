"""
CLI tests: commands, output, exit codes, explicit .env loading, redacted errors and
the optional serve command. The agent is replaced by a fake, so nothing is called.

Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["APP_API_KEY"] = "test-api-key"

from datavyn.cli import EXIT_CONFIG, EXIT_FAILED, EXIT_OK, EXIT_UNEXPECTED, build_parser, main  # noqa: E402
from datavyn.config import LLMConfigurationError  # noqa: E402
from datavyn.models.results import RunResult, SQLResult  # noqa: E402

SECRET = "sk-cli-SECRET-KEY-55555"

SUCCESS = RunResult(route="sql", success=True, status="success", message="There are 2 users.",
                    sql=SQLResult(status="success", row_count=1))
FAILURE = RunResult(route="sql", success=False, status="rejected", message="Not allowed.", error="unsafe_sql")


def fake_agent(**methods):
    agent = mock.MagicMock()
    agent.run.return_value = methods.get("run", SUCCESS)
    agent.sql.run.return_value = methods.get("sql", SUCCESS)
    agent.etl.run.return_value = methods.get("etl", SUCCESS)
    return agent


class CLITestCase(unittest.TestCase):

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"DATA_AGENT_LLM_PROVIDER": "openai"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.tmp = Path(tempfile.mkdtemp())

    def run_cli(self, argv, agent=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(redirect_stdout(out))
            stack.enter_context(redirect_stderr(err))
            if agent is not None:
                stack.enter_context(mock.patch("datavyn.client.DataAgent", return_value=agent))
            code = main(argv + ["--env-file", str(self.tmp / "none.env")])
        return code, out.getvalue(), err.getvalue()


class CommandTests(CLITestCase):

    def test_parser_defines_all_commands(self):
        parser = build_parser()
        for argv in (["ask", "q"], ["sql", "q"], ["etl", "r"], ["serve"]):
            args = parser.parse_args(argv)
            self.assertEqual(args.command, argv[0])

    def test_ask_prints_the_message_and_exits_zero(self):
        agent = fake_agent()
        code, out, err = self.run_cli(["ask", "How many users?"], agent)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(out.strip(), "There are 2 users.")
        self.assertEqual(err, "")
        agent.run.assert_called_once_with("How many users?")

    def test_sql_command_calls_sql_agent(self):
        agent = fake_agent()
        code, out, _ = self.run_cli(["sql", "How many users?"], agent)
        self.assertEqual(code, EXIT_OK)
        agent.sql.run.assert_called_once_with("How many users?")
        agent.run.assert_not_called()

    def test_etl_command_calls_etl_agent(self):
        agent = fake_agent()
        code, _, _ = self.run_cli(["etl", "extract users"], agent)
        self.assertEqual(code, EXIT_OK)
        agent.etl.run.assert_called_once_with("extract users", expected_operations=None)

    def test_failed_result_exits_one_and_reports_status_on_stderr(self):
        code, out, err = self.run_cli(["ask", "drop users"], fake_agent(run=FAILURE))
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(out.strip(), "Not allowed.")
        self.assertIn("Status: rejected (unsafe_sql)", err)

    def test_json_output_is_the_full_result(self):
        code, out, _ = self.run_cli(["ask", "q", "--json"], fake_agent(run=FAILURE))
        self.assertEqual(code, EXIT_FAILED)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "rejected")
        self.assertFalse(payload["success"])

    def test_provider_and_model_flags_reach_the_agent(self):
        agent = fake_agent()
        factory = mock.MagicMock(return_value=agent)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("datavyn.client.DataAgent", factory), redirect_stdout(out), redirect_stderr(err):
            main(["ask", "q", "--provider", "anthropic", "--model", "claude-x",
                  "--env-file", str(self.tmp / "none.env")])
        factory.assert_called_once_with(provider="anthropic", model="claude-x")


class ExitCodeAndErrorTests(CLITestCase):

    def test_missing_model_is_a_configuration_error_with_exit_two(self):
        # Real client, no model configured: the error names the variable and nothing else.
        code, out, err = self.run_cli(["ask", "how many users"])
        self.assertEqual(code, EXIT_CONFIG)
        self.assertIn("Configuration error", err)
        self.assertIn("DATA_AGENT_LLM_MODEL", err)
        self.assertNotIn(SECRET, err)

    def test_configuration_error_raised_during_run_exits_two(self):
        agent = fake_agent()
        agent.run.side_effect = LLMConfigurationError("No model configured for provider 'openai'.")
        code, _, err = self.run_cli(["ask", "q"], agent)
        self.assertEqual(code, EXIT_CONFIG)
        self.assertIn("No model configured", err)

    def test_empty_question_is_an_input_error_with_exit_two(self):
        agent = fake_agent()
        agent.run.side_effect = ValueError("The question must be a non-empty string.")
        code, _, err = self.run_cli(["ask", "  "], agent)
        self.assertEqual(code, EXIT_CONFIG)
        self.assertIn("Invalid input", err)

    def test_unexpected_error_prints_only_the_exception_type(self):
        agent = fake_agent()
        agent.sql.run.side_effect = RuntimeError(f"provider rejected key {SECRET}")
        code, out, err = self.run_cli(["sql", "q"], agent)
        self.assertEqual(code, EXIT_UNEXPECTED)
        self.assertIn("Unexpected error (RuntimeError)", err)
        self.assertNotIn(SECRET, err + out)

    def test_bad_limit_in_environment_is_a_configuration_error(self):
        with mock.patch.dict(os.environ, {"DATA_AGENT_ETL_MAX_TOOL_CALLS": "zero"}):
            code, _, err = self.run_cli(["etl", "extract"])
        self.assertEqual(code, EXIT_CONFIG)
        self.assertIn("DATA_AGENT_ETL_MAX_TOOL_CALLS", err)

    def test_missing_arguments_exit_with_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            main(["ask"])
        self.assertEqual(ctx.exception.code, 2)


class EnvFileTests(CLITestCase):

    def test_env_file_is_loaded_explicitly_before_the_agent_is_built(self):
        env_file = self.tmp / "custom.env"
        env_file.write_text("DATA_AGENT_LLM_MODEL=model-from-file\n")
        seen = {}

        def factory(**kwargs):
            seen["model"] = os.environ.get("DATA_AGENT_LLM_MODEL")
            return fake_agent()

        with mock.patch("datavyn.client.DataAgent", side_effect=factory), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main(["ask", "q", "--env-file", str(env_file)])
        self.assertEqual(seen["model"], "model-from-file")

    def test_missing_env_file_is_not_an_error(self):
        code, _, _ = self.run_cli(["ask", "q"], fake_agent())
        self.assertEqual(code, EXIT_OK)


class ServeTests(CLITestCase):

    def test_serve_without_server_extra_explains_how_to_install(self):
        with mock.patch.dict(sys.modules, {"uvicorn": None}):
            code, _, err = self.run_cli(["serve"])
        self.assertEqual(code, EXIT_CONFIG)
        self.assertIn("pip install 'datavyn[server]'", err)

    def test_serve_runs_uvicorn_on_the_requested_address(self):
        import uvicorn
        with mock.patch.object(uvicorn, "run") as run:
            code, _, err = self.run_cli(["serve", "--host", "127.0.0.1", "--port", "9123"])
        self.assertEqual(code, EXIT_OK)
        args, kwargs = run.call_args
        self.assertEqual(kwargs["host"], "127.0.0.1")
        self.assertEqual(kwargs["port"], 9123)

    def test_serve_warns_when_no_api_key_is_configured(self):
        import uvicorn
        with mock.patch.object(uvicorn, "run"), mock.patch.dict(os.environ, {}, clear=True):
            code, _, err = self.run_cli(["serve"])
        self.assertEqual(code, EXIT_OK)
        self.assertIn("APP_API_KEY is not set", err)


if __name__ == "__main__":
    unittest.main()
