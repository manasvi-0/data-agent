"""
Command-line interface: `datavyn ask|sql|etl|serve`.

Exit codes:
  0  the request succeeded
  1  the request ran but did not succeed (see the status line on stderr)
  2  configuration or usage error (nothing was run)
  3  unexpected error (only the exception type is printed)

The CLI is an entry point, so it is allowed to read a .env file. The library never does.
Error text printed here names settings and variables, never their values.
"""
import argparse
import os
import sys
from typing import Optional, Sequence

from datavyn.config import LLMConfigurationError, load_env_file

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2
EXIT_UNEXPECTED = 3

SERVER_HINT = "The HTTP API needs the server extra. Install it with: pip install 'datavyn[server]'"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--env-file", default=".env", help="env file to load (default: .env; missing is fine)")
    parser.add_argument("--provider", help="LLM provider: openai, anthropic, google, openai-compatible")
    parser.add_argument("--model", help="model name for every level (overrides DATA_AGENT_LLM_MODEL)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datavyn",
        description="Ask questions of your database or extract data from public APIs.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="route the question to SQL or ETL automatically")
    ask.add_argument("question", help="the question or request")
    _add_common(ask)

    sql = commands.add_parser("sql", help="run a question directly against the database")
    sql.add_argument("question", help="the question")
    _add_common(sql)

    etl = commands.add_parser("etl", help="run an extract or transform request directly (no database needed)")
    etl.add_argument("request", help="the extraction or transformation request")
    etl.add_argument("--expect", metavar="OPS",
                     help="comma-separated operations that must complete, e.g. extract,transform")
    _add_common(etl)

    serve = commands.add_parser("serve", help="run the optional HTTP API (needs datavyn[server])")
    serve.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    serve.add_argument("--env-file", default=".env", help="env file to load (default: .env)")
    return parser


def _serve(args: argparse.Namespace) -> int:
    load_env_file(args.env_file)
    try:
        import uvicorn
        from datavyn.api.main_api import app
    except ImportError:
        print(SERVER_HINT, file=sys.stderr)
        return EXIT_CONFIG
    if not os.environ.get("APP_API_KEY"):
        print("APP_API_KEY is not set: protected endpoints will refuse requests.", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port)
    return EXIT_OK


def _run(args: argparse.Namespace) -> int:
    from datavyn.client import DataAgent

    load_env_file(args.env_file)
    try:
        agent = DataAgent(provider=args.provider, model=args.model)
    except (LLMConfigurationError, RuntimeError, ValueError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return EXIT_CONFIG

    try:
        if args.command == "ask":
            result = agent.run(args.question)
        elif args.command == "sql":
            result = agent.sql.run(args.question)
        else:
            expected = args.expect.split(",") if args.expect else None
            result = agent.etl.run(args.request, expected_operations=expected)
    except LLMConfigurationError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return EXIT_CONFIG
    except ValueError as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return EXIT_CONFIG
    except Exception as error:  # the message may contain provider or driver detail; print the type only
        print(f"Unexpected error ({type(error).__name__}). Check the configuration and try again.",
              file=sys.stderr)
        return EXIT_UNEXPECTED

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(result.message)
        if not result.success:
            detail = f" ({result.error})" if result.error else ""
            print(f"Status: {result.status}{detail}", file=sys.stderr)
    return EXIT_OK if result.success else EXIT_FAILED


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return _serve(args)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
