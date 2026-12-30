# Changelog

## 0.1.0 (alpha)

Experimental: the Anthropic, Google and OpenAI-compatible providers have not been live-tested. Column exclusion is not a security boundary; enforce column access in the database.

### Breaking changes
- **Renamed to datavyn** before the first release (the PyPI name `data-agent` is taken). The distribution, the Python package (`import datavyn`) and the CLI (`datavyn`) are renamed. `DataAgent` keeps its name. Environment variables keep their `DATA_AGENT_` prefix, so existing `.env` files still work.
- **No default LLM model.** The built-in OpenAI model names were removed because they were not verified. Set `DATA_AGENT_LLM_MODEL`, or `DATA_AGENT_MODEL_LOW` / `_MEDIUM` / `_HIGH`, or inject a `custom_model`. Without one, a request fails with a configuration error that names the variables to set.
- **`/chat` response.** The `success` flag now comes from the framework's `RunResult`. An empty SQL result is `success: true` with `status: "empty"`. The response keeps `success`, `message` and `route`, and adds `status`.
- **`DatabaseUtil.execute_sql` returns an `SQLResult`** instead of a string or `None`.
- **Nodes return partial state updates.** Code that calls the graph's internal node functions directly must expect dict updates.
- **ETL output names are unique.** Files are named `extracted_data_<UTC timestamp>_<uuid>.<ext>` (or `transformed_data_...`). Pass `overwrite=True` to `ETLTools.extract_load` or `transform_file` to use the fixed name and replace an existing file. The LLM tools never overwrite.

### Fixed
- Each graph message was recorded several times because nodes returned the whole message history and the message reducer appended it again.
- SQL rejections, connection failures and query errors are reported as structured failures, not passed to the LLM as text.

### Added
- **Per-round and total tool-call limits.** `DATA_AGENT_ETL_MAX_TOOL_CALLS_PER_ROUND` (default 5) and `DATA_AGENT_ETL_MAX_TOTAL_TOOL_CALLS` (default 10), alongside the existing round limit. They are checked before any tool of a step runs. A refused step runs none of its tools. Also available as `DataAgent(max_tool_calls_per_round=..., max_total_tool_calls=...)`.
- **JSON Lines input.** `.json` and `.jsonl` files are read as standard JSON when they are one document, and as JSON Lines otherwise. Output from extraction and transformation reads back through the same reader.
- **Expected ETL operations.** `agent.etl.run(request, expected_operations=["extract", "transform"])` and `datavyn etl --expect extract,transform`. A request whose listed operations did not all run returns `status: "etl_incomplete"` with `missing_operations`. Checked deterministically, with no extra LLM call. Omitting the argument keeps the previous behaviour.
- **Privacy controls.** `PrivacySettings` (`DATA_AGENT_SAMPLE_ROWS`, `DATA_AGENT_EXCLUDED_COLUMNS`, `DATA_AGENT_ETL_PREVIEW_ROWS`). Sample rows are off by default. Excluded columns are left out of the schema and samples, queries naming them are rejected, and their values are redacted in results and ETL previews.
- `PrivacySettings` is exported from `datavyn` and accepted by `DataAgent(privacy=...)`.

### Security
- **Request body limit enforced for chunked requests.** Bodies over 8 KB get HTTP 413, whether they declare `Content-Length` or are sent chunked. Previously only a declared length was checked.
- **Quoted SQL identifiers.** A quoted name equal to a forbidden keyword or function (for example `"pg_sleep"(1)`) is rejected. Empty quoted identifiers are rejected. Excluded-column checks now include quoted identifiers and ignore string literals and comments, so a value such as `'email'` no longer blocks a query.
- **DNS rebinding closed.** Each request resolves its host once. Every address must be public. The connection goes to the validated address, with HTTPS certificate verification against the original hostname. The DNS answer is not looked up again.
- **Redirects are revalidated.** Followed up to 3 hops. Each hop is resolved, checked and pinned again. A redirect to a non-public address is refused. A redirect without a `Location` header is refused.
- **Proxies cause refusal.** If `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY` is set, extraction is refused rather than sent through a proxy that would resolve the destination itself.
- URLs with embedded credentials are refused.
- Column exclusion is documented as not a security boundary. `sql/restricted_access_example.sql` shows column-level grants and restricted views (an example only, never run by the framework).

### Changed
- `feed_db.py` moved to `scripts/feed_db.py`. Its confirmation gate (`FEED_DB_CONFIRM_TRUNCATE`) is unchanged. It is excluded from distributions.
- `.github/workflows/ci.yml` uses action versions that run on Node 24.
- Live testing: OpenAI has been exercised live. Anthropic, Google and OpenAI-compatible providers have not yet been live-tested.

