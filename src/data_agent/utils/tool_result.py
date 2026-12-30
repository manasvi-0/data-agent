"""
Structured results for ETL tool calls.

Tools return a ToolResult, which is serialised to JSON as the ToolMessage content.
The API reads these back from the graph messages to decide the request's success.
"""
import json
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

from langchain_core.messages import ToolMessage

_MARKER = "tool_result"


@dataclass(frozen=True)
class ToolResult:
    operation: str                      # "extract" or "transform"
    success: bool
    message: str                        # human-readable summary for the LLM and the user
    output_path: Optional[str] = None   # path relative to the project root
    record_count: Optional[int] = None  # rows written on success
    error: Optional[str] = None         # reason on failure
    details: Optional[str] = None       # extra information, e.g. the executed transform plan (JSON text)

    def to_json(self) -> str:
        payload = asdict(self)
        payload["type"] = _MARKER
        return json.dumps(payload, ensure_ascii=False)


def parse_tool_result(content) -> Optional[ToolResult]:
    """Return the ToolResult encoded in a ToolMessage content string, or None."""
    if not isinstance(content, str):
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("type") != _MARKER:
        return None
    fields = {name: data.get(name) for name in ToolResult.__dataclass_fields__}
    try:
        return ToolResult(**fields)
    except TypeError:
        return None


def latest_results(messages: Iterable) -> dict[str, ToolResult]:
    """
    Map each operation to its most recent result in this request.
    Messages are in chronological order, so later entries overwrite earlier ones.
    Earlier failures are superseded by a later success for the same operation.
    """
    latest: dict[str, ToolResult] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            result = parse_tool_result(message.content)
            if result is not None:
                latest[result.operation] = result
    return latest


def request_succeeded(messages: Iterable, route: Optional[str]) -> bool:
    """
    Final success of one request, computed only from this request's messages.

    ETL requests succeed when at least one operation ran and every operation's
    latest result succeeded. A request routed to ETL that completed no
    operation did not do what was asked, so it is not a success.
    SQL requests have no tool results here; their success is not yet tracked.
    """
    if route != "etl":
        return True
    results = latest_results(messages)
    if not results:
        return False
    return all(result.success for result in results.values())
