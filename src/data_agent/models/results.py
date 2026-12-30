"""
Structured outcomes of a request, produced by the core framework.

SQLResult describes one SQL execution attempt. RunResult describes a whole
request (SQL or ETL) and is the only thing the API needs to serialise. Success
is decided here, not in the web layer, so every caller of the framework gets
the same answer.
"""
from typing import Any, Iterable, Literal, Optional

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

from data_agent.utils.tool_result import ToolResult, latest_results, request_succeeded

SQLStatus = Literal["success", "empty", "rejected", "connection_error", "schema_error", "execution_error"]

# Statuses where the query ran as intended. An empty result is a valid answer, not a failure.
SQL_SUCCESS_STATUSES = ("success", "empty")


class SQLResult(BaseModel):
    """Outcome of one SQL query. `message` is safe to show to users; raw database errors are not stored."""

    status: SQLStatus = Field(..., description="What happened to the query")
    columns: list[str] = Field(default_factory=list, description="Column names of the result set")
    rows: list[Any] = Field(default_factory=list, description="Rows returned (at most the configured maximum)")
    row_count: int = Field(0, description="Number of rows returned")
    message: str = Field("", description="Short explanation suitable for users")
    error: Optional[str] = Field(None, description="Machine-readable error code when the query did not succeed")

    @property
    def succeeded(self) -> bool:
        return self.status in SQL_SUCCESS_STATUSES


class RunResult(BaseModel):
    """
    Final outcome of one request.

    status is one of:
      SQL:  success, empty (no rows, still a success), rejected, connection_error,
            schema_error, execution_error
      ETL:  success, etl_failed, etl_not_run, tool_limit_exceeded
      other: no_route

    ETL success means that at least one operation ran and that every operation that
    ran succeeded. It does NOT verify that every operation the user asked for was
    carried out: if the model performs only some of the requested steps and stops,
    success is still True. Check `operations` to see what actually ran.
    """

    route: Optional[str] = Field(None, description="'sql' or 'etl', as chosen by the router")
    success: bool = Field(..., description="Whether the requested work was carried out")
    status: str = Field(..., description="Machine-readable outcome, see class docstring")
    message: str = Field("", description="The final answer shown to the user")
    error: Optional[str] = Field(None, description="Machine-readable reason when success is False")
    sql: Optional[SQLResult] = Field(None, description="SQL outcome, for SQL requests")
    operations: list[ToolResult] = Field(default_factory=list,
                                         description="Latest result of each ETL operation, for ETL requests")


def message_text(message: Optional[BaseMessage]) -> str:
    """Text of a message. Multi-part content (list of blocks) is joined into one string."""
    if message is None:
        return "No response generated."
    content = message.content
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def build_run_result(messages: Iterable, route: Optional[str], sql_result: Optional[SQLResult] = None,
                     tool_call_limit_reached: bool = False) -> RunResult:
    """
    Decide the outcome of a request from the messages it produced and, for SQL,
    the SQL result. The LLM's final wording never decides success.
    """
    messages = list(messages)
    message = message_text(messages[-1] if messages else None)

    if route == "sql":
        if sql_result is None:
            return RunResult(route=route, success=False, status="execution_error", message=message,
                             error="No SQL result was produced.")
        return RunResult(route=route, success=sql_result.succeeded, status=sql_result.status,
                         message=message, sql=sql_result,
                         error=None if sql_result.succeeded else (sql_result.error or sql_result.status))

    if route == "etl":
        results = latest_results(messages)
        if tool_call_limit_reached:
            return RunResult(route=route, success=False, status="tool_limit_exceeded", message=message,
                             error="The ETL tool-call limit was reached; the request was stopped.",
                             operations=list(results.values()))
        success = request_succeeded(messages, route)
        failed = [r for r in results.values() if not r.success]
        if success:
            status, error = "success", None
        elif results:
            status, error = "etl_failed", (failed[0].error if failed else "etl_failed")
        else:
            status, error = "etl_not_run", "No ETL operation was carried out."
        return RunResult(route=route, success=success, status=status, message=message,
                         error=error, operations=list(results.values()))

    return RunResult(route=route, success=False, status="no_route", message=message,
                     error="The request was not routed to SQL or ETL.")
