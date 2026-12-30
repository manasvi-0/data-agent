# Changelog

## 0.1.0 (release candidate, pending review)

### Breaking changes
- **No default LLM model.** The built-in OpenAI model names were removed because they were not verified. Set `DATA_AGENT_LLM_MODEL`, or `DATA_AGENT_MODEL_LOW` / `_MEDIUM` / `_HIGH`, or inject a `custom_model`. Without one, a request fails with a configuration error that names the variables to set.
- **`/chat` response.** The `success` flag now comes from the framework's `RunResult`. An empty SQL result is `success: true` with `status: "empty"`. The response keeps `success`, `message` and `route`, and adds `status`.
- **`DatabaseUtil.execute_sql` returns an `SQLResult`** instead of a string or `None`.
- **Nodes return partial state updates.** Code that calls the graph's internal node functions directly must expect dict updates.
- **ETL output names are unique.** Files are named `extracted_data_<UTC timestamp>_<uuid>.<ext>` (or `transformed_data_...`). Pass `overwrite=True` to `ETLTools.extract_load` or `transform_file` to use the fixed name and replace an existing file. The LLM tools never overwrite.

### Fixed
- Each graph message was recorded several times because nodes returned the whole message history and the message reducer appended it again.
- SQL rejections, connection failures and query errors are reported as structured failures, not passed to the LLM as text.
