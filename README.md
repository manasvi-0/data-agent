# Datavyn

[![PyPI](https://img.shields.io/pypi/v/datavyn)](https://pypi.org/project/datavyn/) [![Python](https://img.shields.io/badge/Python-3.14%2B-blue)](https://pypi.org/project/datavyn/)

A self-hosted Python framework for natural-language PostgreSQL queries and AI-assisted ETL. Bring your own LLM provider, model, API key and database. Use Datavyn as a Python library, CLI or optional HTTP API.

**Release:** v0.1.0 (alpha) · [PyPI](https://pypi.org/project/datavyn/) · [GitHub](https://github.com/manasvi-0/datavyn)

```bash
pip install datavyn
```

> OpenAI has been exercised live. Anthropic, Google and OpenAI-compatible providers remain experimental and have not been live-tested. Breaking changes are possible before 1.0. Data may be sent to your configured LLM provider; see Privacy controls.

## Working flow

```mermaid
flowchart TD
    A[Python SDK / CLI / HTTP API] --> B[Intent router]
    B --> C[SQL agent]
    B --> D[ETL agent]
    C --> E[Schema discovery]
    E --> F[SQL generation]
    F --> G[Deterministic SQL validation]
    G --> H[Read-only PostgreSQL execution]
    H --> I[Result summarization]
    D --> J[Tool planning]
    J --> K[Validated extraction or transformation]
    K --> L[File output and operation status]
    I --> M[Structured RunResult]
    L --> M
```

Direct SQL and ETL calls bypass the intent router. ETL-only usage does not require a database. The framework does not execute model-generated Python code.

## Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Python usage](#python-usage)
- [Command line](#command-line)
- [Results and statuses](#results-and-statuses)
- [ETL behaviour and limits](#etl-behaviour-and-limits)
- [Privacy controls](#privacy-controls)
- [Optional HTTP API](#optional-http-api)
- [Security](#security)
- [Examples](#examples)
- [Development and tests](#development-and-tests)
- [Limitations](#limitations)

## Installation

Requires Python 3.14 or newer. The core install has no LLM provider and no web server.

Install the published package from PyPI. Choose the extra for your LLM provider or optional functionality:

```bash
pip install datavyn                       # core library and CLI
pip install 'datavyn[openai]'             # + OpenAI (also used by openai-compatible endpoints)
pip install 'datavyn[anthropic]'          # + Anthropic
pip install 'datavyn[google]'             # + Google Gemini
pip install 'datavyn[openai-compatible]'  # + any OpenAI-compatible server (local or gateway)
pip install 'datavyn[server]'             # + the optional HTTP API (FastAPI, uvicorn)
pip install 'datavyn[parquet]'            # + Parquet output for ETL
pip install 'datavyn[all-providers]'      # all three providers
```

Install the extra for the provider you use. If it is missing, the framework raises an error that names the extra to install. For example, to use OpenAI with the HTTP API:

```bash
pip install 'datavyn[openai,server]'
```

Verify installation:

```bash
python -m pip show datavyn
datavyn --help
```

### Install from source

```bash
git clone https://github.com/manasvi-0/datavyn.git
cd datavyn
uv sync --all-extras
uv build
```

Use the source checkout for development and repository examples.

## Configuration

Configuration comes from keyword arguments, a `Settings` object, or environment variables, in that order of precedence. The library never reads a `.env` file by itself. Scripts call `load_env_file()`, and the CLI loads `.env` explicitly.

Copy `.env.example` to `.env` and fill in the values you need. The example file contains placeholders only.

| Variable | Meaning |
|---|---|
| `DATA_AGENT_LLM_PROVIDER` | `openai` (default; live-tested), `anthropic`, `google` or `openai-compatible` (experimental, not live-tested) |
| `DATA_AGENT_LLM_MODEL` | Model name for every level. **Required**: there is no default model. |
| `DATA_AGENT_MODEL_LOW` / `_MEDIUM` / `_HIGH` | Optional per-level model names. Each overrides `DATA_AGENT_LLM_MODEL`. |
| `DATA_AGENT_LLM_API_KEY` | API key for the provider. Otherwise the provider's standard variable is used (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`). |
| `DATA_AGENT_LLM_BASE_URL` | Endpoint URL. Required for `openai-compatible`. |
| `DATA_AGENT_LLM_TEMPERATURE`, `DATA_AGENT_LLM_TIMEOUT` | Passed to the provider where it supports them. |
| `host`, `port`, `database`, `user`, `password` | PostgreSQL connection. Needed only for SQL. |
| `DATA_AGENT_ETL_MAX_TOOL_CALLS` | Tool-call rounds allowed per ETL request. Default 10. |
| `DATA_AGENT_ETL_MAX_TOOL_CALLS_PER_ROUND` | Individual tool calls allowed in one round. Default 5. |
| `DATA_AGENT_ETL_MAX_TOTAL_TOOL_CALLS` | Individual tool calls allowed in one ETL request. Default 10. |
| `DATA_AGENT_DATA_DIR` | Folder ETL may read and write. Default `./data`. |
| `APP_API_KEY` | Key required by the HTTP API. Needed only when you run `serve`. |

Rules to be aware of:

- **No default model.** Every provider needs a model name, or a `custom_model` you pass in. A request made without one fails with a configuration error that names the variable to set.
- Only one of the provider keys is used: the one for the provider you choose.
- Credentials are never shown in `repr()`, logs, or error messages. Configuration errors name variables, not values.

### Using a `.env` file from Python

```python
from datavyn import DataAgent, load_env_file

load_env_file()          # explicit; reads ./.env if present, existing variables win
agent = DataAgent()      # settings come from the environment
```

## Python usage

```python
from datavyn import DataAgent, DatabaseSettings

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
from datavyn import DataAgent

model = ChatOpenAI(model="your-model-name", temperature=0)
agent = DataAgent(custom_model=model)
```

### Settings objects

```python
from datavyn import DataAgent, Settings, LLMSettings, DatabaseSettings, ETLSettings, settings_from_env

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

The CLI is installed as `datavyn`.

```bash
datavyn ask "How many users signed up last month?"   # routed automatically
datavyn sql "Show the 5 most recent orders."
datavyn etl "Extract https://example.com/api/users as csv into the folder users"
datavyn ask "..." --json                              # full RunResult as JSON
datavyn ask "..." --provider anthropic --model your-model-name
datavyn ask "..." --env-file path/to/other.env        # default is ./.env (missing is fine)
datavyn etl "..." --expect extract,transform          # etl_incomplete unless both operations ran
datavyn serve --host 127.0.0.1 --port 8000            # optional HTTP API, needs the server extra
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
| `missing_operations` | ETL operations you expected (see below) that did not run successfully. Empty when none were expected. |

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
| `etl_not_run` | etl | false | The model did not carry out any operation, and none was expected. |
| `etl_incomplete` | etl | false | You listed expected operations (`expected_operations` / `--expect`) and at least one did not run. |
| `tool_limit_exceeded` | etl | false | A tool-call limit was exceeded (rounds, calls per round, or total calls). The request was stopped, and the tools from the refused step did not run. `error` names the limit. |
| `no_route` | other | false | The request could not be routed. |

### ETL success is not a guarantee of completion, unless you say what to expect

By default, an ETL `success` means only that at least one operation ran and every operation that ran succeeded. If your request has two steps and the model performs only the first and then stops, the result is still `success=True`.

To check completion, name the operations you need. The check is deterministic: no extra LLM call is made.

```python
result = agent.etl.run("Extract https://example.com/api/users as csv into the folder users",
                       expected_operations=["extract", "transform"])
if result.status == "etl_incomplete":
    print("Missing:", result.missing_operations)
```

From the command line: `datavyn etl "..." --expect extract,transform`.

With expected operations, `success` is true only when every listed operation ran and succeeded. Otherwise the status is `etl_incomplete` (a listed operation never ran) or `etl_failed` (one ran and failed). Leaving `expected_operations` out keeps the previous behaviour. Valid names are `extract` and `transform`. Any other value raises `ValueError` before any work is done.

Always inspect `result.operations` and the output files before relying on a result.

The final message from the model is never used to decide success. A model that says "done" after a failed operation still gets `success=False`.

## ETL behaviour and limits

- **Extraction** fetches a public `http(s)` JSON endpoint and writes the records as CSV, JSON Lines (`json` format) or Parquet. Accepted payloads are a top-level array, an object wrapping a list (`results`, `data`, `items`, `records`), or a single object. Nested objects are flattened into columns. Nested lists are stored as JSON text.
- **Transformation** applies a validated plan of predefined operations (select, drop, rename, filter, sort, limit, de-duplicate, drop missing values) to a CSV, JSON or JSON Lines file (`.csv`, `.json`, `.jsonl`) in `data/`. Output is CSV or JSON Lines. No code is generated or run.
- **JSON reading.** A `.json` or `.jsonl` file is read as a standard JSON document (an array of records or one object) when it is one, and as JSON Lines otherwise. Output from extraction and transformation reads back through the same reader.
- **Output files** are named `extracted_data_<UTC timestamp>_<uuid>.<ext>` (or `transformed_data_...`), so repeated runs never overwrite each other. To write a fixed name and replace an existing file, use `overwrite=True` when calling `ETLTools` directly. The LLM tools never overwrite.
- **Tool-call limits.** One ETL request is limited three ways, and each is checked before any tool of the step runs:
  - rounds (model turns that request tools): `DATA_AGENT_ETL_MAX_TOOL_CALLS`, default 10;
  - individual tool calls in one round: `DATA_AGENT_ETL_MAX_TOOL_CALLS_PER_ROUND`, default 5;
  - individual tool calls in the whole request: `DATA_AGENT_ETL_MAX_TOTAL_TOOL_CALLS`, default 10.
  If a step would exceed a limit, the request stops with `tool_limit_exceeded`, and none of that step's tools run. `error` says which limit applied.
- **Network safety.** Each request resolves its host once. Every resolved address must be public (not private, loopback, link-local or reserved), or the request is refused. The connection then goes to that validated address directly, so a DNS answer that changes later cannot redirect it. HTTPS keeps full certificate verification against the original hostname. Redirects (at most 3) are checked the same way at every hop, and a redirect to a non-public address is refused. URLs with embedded credentials are refused. Responses are capped at 10 MB and requests time out after 5 s to connect and 20 s to read.
- **Proxies are refused.** If `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY` is set in the environment, extraction is refused. A proxy would resolve the destination itself, outside these checks. Unset those variables to extract.
- **Paths.** Files may only be read from and written to inside the data folder.

## Privacy controls

> **Column exclusion is not a security boundary.** `DATA_AGENT_EXCLUDED_COLUMNS` keeps the named columns out of the schema shown to the model, rejects queries that name them, and redacts their values in results. It does not stop a query that the model writes without naming the column, a whole-row reference such as `SELECT u FROM users u`, or a function that serialises a row. Anyone who needs a column kept from the application must enforce that in the database. Grant the read-only role only the columns it may read, using column-level grants or restricted views. See [sql/restricted_access_example.sql](sql/restricted_access_example.sql) for an example, which is not run by the framework.


Your data reaches the LLM provider you configure. The framework controls how much:

| Setting | Env variable | Default | Effect |
|---|---|---|---|
| `privacy.sample_rows` | `DATA_AGENT_SAMPLE_ROWS` | `0` | Rows per table sent in the schema prompt. `0` sends none. Maximum 20. |
| `privacy.excluded_columns` | `DATA_AGENT_EXCLUDED_COLUMNS` | none | Comma-separated column names excluded from schema and previews and redacted by name in results. |
| `privacy.etl_preview_rows` | `DATA_AGENT_ETL_PREVIEW_ROWS` | `3` | Rows of an input file sent for transformation planning. `0` sends column names only. Maximum 100. |

What the framework does with excluded columns:

- They are left out of the schema the model sees, and of any sample rows.
- A generated query that names an excluded column is rejected before it runs.
- Their values are replaced with `[REDACTED]` in query results before the results reach the model or the user.
- They are dropped from ETL previews.

Matching is by column name, case-insensitive. Excluding a column does not stop it being used in a query that does not name it, such as `SELECT *`; the value is then redacted.

**What is sent to the provider, unchanged by these settings:**

- The user's question, the schema (table and column names and types), and the generated SQL.
- SQL results, up to 1000 rows, to write the answer. Exclude sensitive columns, or limit access with the read-only role, if the rows are sensitive.
- ETL: the column names and the preview rows (default 3) of any file the model reads for transformation planning. The extracted API data is not sent to the model.

Use a provider and a database role whose data handling you accept. The framework does not anonymise data.

## Optional HTTP API

The API is optional and needs the `server` extra. It exposes a subset of the structured `RunResult` fields. Configure your LLM and, for SQL, your database before calling `/chat`.

```bash
pip install 'datavyn[openai,server]'  # substitute your provider extra if needed
export APP_API_KEY="a-long-random-string"     # required; without it protected endpoints refuse requests
datavyn serve --host 127.0.0.1 --port 8000
```

- `POST /chat` with header `X-API-Key` and body `{"message": "..."}` returns `{"success", "message", "route", "status"}`.
- `GET /health` returns `{"status": "ok"}` without touching the database or the LLM.
- The API rate-limits `/chat` per client (`CHAT_RATE_LIMIT_PER_MINUTE`, default 20).
- Request bodies are limited to 8 KB. A larger body is refused with HTTP 413, whether it is declared with `Content-Length` or sent chunked. The body is read up to the limit before the request is handled.

## Security

- **SQL is read-only in two places.** A deterministic guard accepts only one `SELECT` or `WITH` statement and rejects data changes, schema changes, transaction control and dangerous functions. Every connection is also opened as a read-only session. Use the read-only role in `sql/readonly_role.sql`.
- **No LLM judges SQL safety.** The guard is code.
- **Quoted identifiers are checked.** A quoted name that is a forbidden keyword or function (for example `"pg_sleep"(1)`) is rejected. Empty quoted identifiers are rejected. Quoted names that merely contain such a word (for example `"Delete Reason"`) are allowed. Excluded-column checks compare unquoted and quoted identifiers, ignore text inside string literals and comments, and are case-insensitive.
- **Privacy controls.** See [Privacy controls](#privacy-controls).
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

To publish a release, see [RELEASING.md](RELEASING.md). The publish workflow uses PyPI Trusted Publishing and holds no credentials.

The suite runs offline. Chat models are scripted fakes, database connections are replaced by fakes, and HTTP is mocked. The one skipped test is a live read-only database check, which runs only with `RUN_LIVE_DB_TESTS=1`.

## Limitations

- **Provider status.** The OpenAI provider has been exercised live. **Anthropic, Google and OpenAI-compatible providers are experimental and have not been live-tested.** Their code paths are covered only by offline tests with scripted models. Verify them against your own account before relying on them.
- **SQL results are sent to the provider** (up to 1000 rows). Sample rows are off by default, but query results are not limited by the privacy settings unless you exclude columns. Column exclusion is not a security boundary (see Privacy controls).
- **ETL completion** is verified only for the operations you name with `expected_operations` / `--expect`. Without that, the framework does not know which operations you asked for.
- **Proxies cause refusal**, not use. See Network safety above.
- **Tool-call limit cost.** When a limit is reached, the model has already been called once more to request the refused step.
- **Whole-row references bypass column exclusion.** `SELECT u FROM users u`, or `row_to_json(u)`, returns a whole row as one value, and name-based exclusion cannot see inside it. Use column-level grants in the read-only role for sensitive columns (`sql/readonly_role.sql` grants whole tables).
- **Model names** are yours to choose. No default is shipped.
- **Concurrency** is per process. The rate limiter and model cache are in memory and are not shared between worker processes.
- **Schema size.** The whole table and column list (minus excluded columns) plus any sample rows is sent to the model. Very large databases may exceed a model's context.
- **Output files are created empty** for a moment while a write is prepared.
- **Single database.** PostgreSQL only.
- **Generated files.** `data/` holds extracted and transformed output, which can contain personal data. It is git-ignored and excluded from distributions. Do not commit it.
