# DATA_AGENT

A self-hosted Python framework for asking questions of a PostgreSQL database in plain language, and for extracting public JSON APIs into files. You bring your own LLM provider, API key, model and database. The framework runs on your machine or your servers. Nothing is sent anywhere except to the LLM provider and database you configure.

> **Status: pre-release (0.1.0).** The offline test suite covers the framework. Live use against each LLM provider has not been verified in this repository. Check the model names and provider behaviour you use before relying on them.

## Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Python usage](#python-usage)
- [Command line](#command-line)
- [Results and statuses](#results-and-statuses)
- [ETL behaviour and limits](#etl-behaviour-and-limits)
- [Optional HTTP API](#optional-http-api)
- [Security](#security)
- [Examples](#examples)
- [Development and tests](#development-and-tests)
- [Limitations](#limitations)

## Installation

Requires Python 3.14 or newer. The core install has no LLM provider and no web server.

> **Not yet published to PyPI.** Install from a built wheel or from a source checkout until a release is published. The commands below show the intended form once it is.

From a source checkout, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras          # development environment with every extra
uv build                      # produces dist/*.whl and dist/*.tar.gz
pip install "dist/data_agent-0.1.0-py3-none-any.whl[openai]"   # from the wheel, with the OpenAI extra
```

Once published, the same extras are available from PyPI:

```bash
pip install data-agent                       # core library and CLI
pip install 'data-agent[openai]'             # + OpenAI (also used by openai-compatible endpoints)
pip install 'data-agent[anthropic]'          # + Anthropic
pip install 'data-agent[google]'             # + Google Gemini
pip install 'data-agent[openai-compatible]'  # + any OpenAI-compatible server (local or gateway)
pip install 'data-agent[server]'             # + the optional HTTP API (FastAPI, uvicorn)
pip install 'data-agent[parquet]'            # + Parquet output for ETL
pip install 'data-agent[all-providers]'      # all three providers
```

Install the extra for the provider you use. If it is missing, the framework raises an error that names the extra to install.

## Configuration

Configuration comes from keyword arguments, a `Settings` object, or environment variables, in that order of precedence. The library never reads a `.env` file by itself. Scripts call `load_env_file()`, and the CLI loads `.env` explicitly.

Copy `.env.example` to `.env` and fill in the values you need. The example file contains placeholders only.

| Variable | Meaning |
|---|---|
| `DATA_AGENT_LLM_PROVIDER` | `openai` (default), `anthropic`, `google` or `openai-compatible` |
| `DATA_AGENT_LLM_MODEL` | Model name for every level. **Required**: there is no default model. |
| `DATA_AGENT_MODEL_LOW` / `_MEDIUM` / `_HIGH` | Optional per-level model names. Each overrides `DATA_AGENT_LLM_MODEL`. |
| `DATA_AGENT_LLM_API_KEY` | API key for the provider. Otherwise the provider's standard variable is used (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`). |
| `DATA_AGENT_LLM_BASE_URL` | Endpoint URL. Required for `openai-compatible`. |
| `DATA_AGENT_LLM_TEMPERATURE`, `DATA_AGENT_LLM_TIMEOUT` | Passed to the provider where it supports them. |
| `host`, `port`, `database`, `user`, `password` | PostgreSQL connection. Needed only for SQL. |
| `DATA_AGENT_ETL_MAX_TOOL_CALLS` | Tool-call rounds allowed per ETL request. Default 10. |
| `DATA_AGENT_DATA_DIR` | Folder ETL may read and write. Default `./data`. |
| `APP_API_KEY` | Key required by the HTTP API. Needed only when you run `serve`. |

Rules to be aware of:

- **No default model.** Every provider needs a model name, or a `custom_model` you pass in. A request made without one fails with a configuration error that names the variable to set.
- Only one of the provider keys is used: the one for the provider you choose.
- Credentials are never shown in `repr()`, logs, or error messages. Configuration errors name variables, not values.

### Using a `.env` file from Python

```python
from data_agent import DataAgent, load_env_file

load_env_file()          # explicit; reads ./.env if present, existing variables win
agent = DataAgent()      # settings come from the environment
```

## Python usage

```python
from data_agent import DataAgent, DatabaseSettings

agent = DataAgent(
    provider="openai",               # or anthropic, google, openai-compatible
    model="your-model-name",         # required unless custom_model is given
    api_key="...",                   # or leave out and use the environment
    database=DatabaseSettings(host="localhost", port=5432, dbname="shop",
                              user="reader", password="..."),
    data_dir="./data",               # where ETL reads and writes files
    max_tool_calls=10,               # ETL tool-call rounds per request
)

agent.run("How many users signed up last month?")   # routed to SQL or ETL
agent.sql.run("Show the 5 most recent orders.")       # SQL only
agent.etl.run("Extract https://example.com/api/users as csv into the folder users")  # ETL only, no database
```

Every call returns a `RunResult` (see [Results and statuses](#results-and-statuses)).

**Lazy by design.** Creating a `DataAgent` reads configuration only. The LLM client, database connection and graphs are created on first use. `agent.etl.run()` never touches the database, so an ETL-only setup needs no database at all.

### Your own chat model

Pass any LangChain chat model that supports `invoke`, `bind_tools` and `with_structured_output`. It is used for every level, and the provider settings are ignored:

```python
from langchain_openai import ChatOpenAI
from data_agent import DataAgent

model = ChatOpenAI(model="your-model-name", temperature=0)
agent = DataAgent(custom_model=model)
```

### Settings objects

```python
from data_agent import DataAgent, Settings, LLMSettings, DatabaseSettings, ETLSettings, settings_from_env

settings = Settings(
    llm=LLMSettings(provider="anthropic", model="your-model-name"),
    database=None,                              # ETL-only
    etl=ETLSettings(max_tool_calls=5),
)
agent = DataAgent(settings)
```

Keyword arguments passed alongside a `Settings` object override the matching fields.

### Errors

- **Configuration errors** raise `LLMConfigurationError` (a `ValueError`) when the request is made. Examples: no model set, unknown provider, missing provider package.
- **Invalid input** (an empty question) raises `ValueError` before any work is done.
- **Operational failures** do not raise. They come back as a `RunResult` with `success=False` and a `status`.

## Command line

The CLI is installed as `data-agent`.

```bash
data-agent ask "How many users signed up last month?"   # routed automatically
data-agent sql "Show the 5 most recent orders."
data-agent etl "Extract https://example.com/api/users as csv into the folder users"
data-agent ask "..." --json                              # full RunResult as JSON
data-agent ask "..." --provider anthropic --model your-model-name
data-agent ask "..." --env-file path/to/other.env        # default is ./.env (missing is fine)
data-agent serve --host 127.0.0.1 --port 8000            # optional HTTP API, needs the server extra
```

Output: the answer is printed to stdout. If the request did not succeed, the status is printed to stderr.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | The request succeeded. |
| 1 | The request ran but did not succeed. See the status on stderr. |
| 2 | Configuration or usage error. Nothing was run. |
| 3 | Unexpected error. Only the exception type is printed. |

## Results and statuses

Every request returns a `RunResult`:

| Field | Meaning |
|---|---|
| `route` | `"sql"` or `"etl"`, as chosen by the router. |
| `success` | Whether the request did its work (see the notes below). |
| `status` | Machine-readable outcome (table below). |
| `message` | The final answer text. |
| `error` | Machine-readable reason when `success` is false. |
| `sql` | `SQLResult` for SQL requests: `status`, `columns`, `rows`, `row_count`, `message`. |
| `operations` | `ToolResult` for each ETL operation: `operation`, `success`, `output_path`, `record_count`, `error`. |

| Status | Route | `success` | Meaning |
|---|---|---|---|
| `success` | sql | true | Query ran and returned rows. |
| `empty` | sql | **true** | Query ran and returned no rows. This is a valid answer, not a failure. |
| `rejected` | sql | false | The generated SQL was not a single read-only `SELECT`. Nothing was run. |
| `connection_error` | sql | false | No database configured, or it could not be reached. |
| `schema_error` | sql | false | The table and column information could not be read. Raw database text is not shown. |
| `execution_error` | sql | false | The query was rejected by the database. The exception type is reported, not the text. |
| `success` | etl | true | At least one operation ran and every operation that ran succeeded. See the caveat below. |
| `etl_failed` | etl | false | An operation that ran failed and was not later retried successfully. |
| `etl_not_run` | etl | false | The model did not carry out any operation. |
| `tool_limit_exceeded` | etl | false | The request used all its tool-call rounds and was stopped. |
| `no_route` | other | false | The request could not be routed. |

### ETL success is not a guarantee of completion

**An ETL `success` does not mean every operation you asked for was carried out.** The rule is: at least one operation ran, and every operation that ran succeeded. If your request has two steps and the model performs only the first and then stops, the result is still `success=True`. The framework does not compare the work against your request. Inspect `result.operations` to see what actually ran, and check the output files, before relying on the result.

The final message from the model is never used to decide success. A model that says "done" after a failed operation still gets `success=False`.

## ETL behaviour and limits

- **Extraction** fetches a public `http(s)` JSON endpoint and writes the records as CSV, JSON lines or Parquet. Accepted payloads are a top-level array, an object wrapping a list (`results`, `data`, `items`, `records`), or a single object. Nested objects are flattened into columns. Nested lists are stored as JSON text.
- **Transformation** applies a validated plan of predefined operations (select, drop, rename, filter, sort, limit, de-duplicate, drop missing values) to a CSV or JSON file in `data/`. No code is generated or run.
- **Output files** are named `extracted_data_<UTC timestamp>_<uuid>.<ext>` (or `transformed_data_...`), so repeated runs never overwrite each other. To write a fixed name and replace an existing file, use `overwrite=True` when calling `ETLTools` directly. The LLM tools never overwrite.
- **Tool-call limit.** A request may use `DATA_AGENT_ETL_MAX_TOOL_CALLS` rounds (default 10). When the model asks for another round, the request stops with `tool_limit_exceeded` and no further tool is run.
- **Network safety.** Hosts that resolve to private, loopback or link-local addresses are refused before any request. Redirects are not followed. Responses are capped at 10 MB and requests time out. The check resolves the host once and the request resolves it again, so a DNS record that changes between the two can bypass the check (see Limitations).
- **Paths.** Files may only be read from and written to inside the data folder.

## Optional HTTP API

The API is optional and needs the `server` extra. It is a thin wrapper: it serialises the same `RunResult`.

```bash
pip install 'data-agent[server]'
export APP_API_KEY="a-long-random-string"     # required; without it protected endpoints refuse requests
data-agent serve --host 127.0.0.1 --port 8000
```

- `POST /chat` with header `X-API-Key` and body `{"message": "..."}` returns `{"success", "message", "route", "status"}`.
- `GET /health` returns `{"status": "ok"}` without touching the database or the LLM.
- The API rate-limits `/chat` per client (`CHAT_RATE_LIMIT_PER_MINUTE`, default 20) and refuses large bodies.

## Security

- **SQL is read-only in two places.** A deterministic guard accepts only one `SELECT` or `WITH` statement and rejects data changes, schema changes, transaction control and dangerous functions. Every connection is also opened as a read-only session. Use the read-only role in `sql/readonly_role.sql`.
- **No LLM judges SQL safety.** The guard is code.
- **Credentials stay out of output.** API keys and database passwords are hidden in `repr()`. Logs record exception types, not driver or provider messages. Database errors are not passed to the model or returned to users.
- **Schema and query failures do not leak detail.** A failed schema read or query returns a structured status with a generic message.
- **No centralised services.** There is no billing, key management, provider health checking or telemetry. You bring your own keys and infrastructure.

## Examples

The [examples](examples/) folder contains runnable scripts:

- [examples/offline_demo.py](examples/offline_demo.py): no key, database or network. Shows the structured result when the tool-call limit stops a request.
  `PYTHONPATH=src python examples/offline_demo.py`
- [examples/etl_only.py](examples/etl_only.py): extract a public API to CSV. Needs an LLM key and calls a paid API.
- [examples/sql_only.py](examples/sql_only.py): ask a question of your database. Needs an LLM key and a database.

Run the examples from a source checkout with `PYTHONPATH=src`, or after installing the package.

## Development and tests

```bash
uv sync --all-extras
.venv/bin/python -B -m unittest discover -s tests -v
```

The suite runs offline. Chat models are scripted fakes, database connections are replaced by fakes, and HTTP is mocked. The one skipped test is a live read-only database check, which runs only with `RUN_LIVE_DB_TESTS=1`.

## Limitations

- **Provider compatibility is not live-verified** for every provider in this repository. Tests use scripted models.
- **DNS rebinding.** The URL check and the HTTP request each resolve the host. A DNS answer that changes between them can reach a non-public address. Mitigation until fixed: run ETL from a network that cannot reach internal services.
- **Sensitive data goes to the LLM provider.** The SQL prompt includes five sample rows per table, and SQL results (up to 1000 rows) are sent to the model to write the answer. ETL transformation sends the first three rows of a file. Do not point the framework at tables whose contents you cannot share with your provider.
- **Proxy environment variables are honoured** for ETL downloads, because `requests` reads `HTTP(S)_PROXY`.
- **ETL completion is not verified** (see above). The framework does not know which operations you asked for.
- **Tool-call limit cost.** When the limit is reached, the model has already been called one more time to request the extra round.
- **Model names** are yours to choose. No default is shipped.
- **Concurrency** is per process. The rate limiter and model cache are in memory and are not shared between worker processes.
- **Schema size.** The whole table and column list plus sample rows is sent to the model. Very large databases may exceed a model's context.
- **Output files are created empty** for a moment while a write is prepared.
- **Single database.** PostgreSQL only.
- **Generated files.** `data/` holds extracted and transformed output, which can contain personal data. It is git-ignored and excluded from distributions. Do not commit it.
