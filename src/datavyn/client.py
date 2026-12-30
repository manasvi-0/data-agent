"""
Public Python interface.

    from datavyn import DataAgent

    agent = DataAgent(provider="openai", model="your-model")
    agent.run("How many users are there?")          # routed to SQL or ETL automatically
    agent.sql.run("How many users are there?")      # SQL only
    agent.etl.run("Extract ... to csv in extract")  # ETL only; needs no database

Construction reads configuration only. No LLM client, database connection or
graph is created until the first call that needs it. Configuration errors
(for example a missing model) raise LLMConfigurationError. Operational outcomes
(a rejected query, an unreachable database, a failed extraction) are returned
as a RunResult with success=False and a machine-readable status.
"""
import dataclasses
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage

from datavyn.agents.orchestrator import build_datavyn
from datavyn.agents.etl_analyst import build_etl_analyst, etl_input
from datavyn.agents.sql_analyst import build_sql_analyst, sql_input
from datavyn.config import DatabaseSettings, PrivacySettings, Settings, settings_from_env
from datavyn.models.results import RunResult, build_run_result, normalise_expected_operations


def _question(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The question must be a non-empty string.")
    return text.strip()


class _Facade:
    """Builds one compiled graph on first use and reuses it."""

    def __init__(self, owner: "DataAgent", build: Callable[[Settings], Any]):
        self._owner = owner
        self._build = build
        self._graph = None
        self._lock = threading.Lock()

    def _compiled(self):
        with self._lock:
            if self._graph is None:
                self._graph = self._build(self._owner.settings)
            return self._graph


class SQLAgent(_Facade):
    """Direct SQL access. Every query is checked by the read-only guard before it runs."""

    def run(self, question: str) -> RunResult:
        text = _question(question)
        output = self._compiled().invoke(sql_input(text))
        return build_run_result(output["messages"], "sql", output.get("sql_result"))


class ETLAgent(_Facade):
    """
    Direct ETL access. Needs an LLM but no database.

    A successful RunResult means that at least one operation ran and every operation
    that ran succeeded. It does not prove that every operation you asked for was
    carried out. Inspect RunResult.operations to see what actually ran.
    """

    def run(self, request: str, *, expected_operations=None) -> RunResult:
        """
        expected_operations: optional list of "extract" and/or "transform". When given,
        success also requires each named operation to have completed. Otherwise the
        run returns status "etl_incomplete". Checked deterministically: no extra LLM call.
        """
        text = _question(request)
        expected = normalise_expected_operations(expected_operations)
        output = self._compiled().invoke(etl_input(text))
        return build_run_result(output["messages"], "etl",
                                tool_call_limit_reached=output.get("tool_call_limit_reached", False),
                                tool_limit_reason=output.get("tool_limit_reason") or None,
                                expected_operations=expected)


class DataAgent:
    """
    Entry point for the framework.

    Settings come from `settings` if given, otherwise from environment variables
    (see .env.example). Keyword arguments override the corresponding settings.
    Nothing is read from a .env file here: call datavyn.load_env_file() first
    if you want one, or let the CLI do it.

    Args:
        settings: A complete Settings object. Optional.
        provider: "openai", "anthropic", "google" or "openai-compatible".
        model, model_low, model_medium, model_high: Model names. There is no default model.
        api_key: Provider API key. Never shown in repr, logs or errors.
        base_url: Endpoint for openai-compatible servers (also supported by openai and anthropic).
        temperature, timeout: Passed to the provider where supported.
        custom_model: Your own LangChain chat model. Used for every level; provider settings are ignored.
        database: DatabaseSettings for SQL. Not needed for ETL.
        data_dir: Folder inside which ETL reads and writes files (default ./data).
        max_tool_calls: Tool-call rounds allowed per ETL request (default 10).
        max_tool_calls_per_round: Individual tool calls allowed in one round (default 5).
        max_total_tool_calls: Individual tool calls allowed per ETL request (default 10).
        privacy: PrivacySettings. Sample rows are off by default; excluded columns are
            never shown to the LLM. See README "Privacy controls".
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        model_low: Optional[str] = None,
        model_medium: Optional[str] = None,
        model_high: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        custom_model: Any = None,
        database: Optional[DatabaseSettings] = None,
        data_dir: Optional[Path] = None,
        max_tool_calls: Optional[int] = None,
        max_tool_calls_per_round: Optional[int] = None,
        max_total_tool_calls: Optional[int] = None,
        privacy: Optional[PrivacySettings] = None,
    ):
        resolved = settings if settings is not None else settings_from_env()
        llm_overrides = {
            "provider": provider, "model": model, "model_low": model_low, "model_medium": model_medium,
            "model_high": model_high, "api_key": api_key, "base_url": base_url,
            "temperature": temperature, "timeout": timeout, "custom_model": custom_model,
        }
        llm_overrides = {name: value for name, value in llm_overrides.items() if value is not None}
        if llm_overrides:
            resolved = dataclasses.replace(resolved, llm=dataclasses.replace(resolved.llm, **llm_overrides))
        if database is not None:
            resolved = dataclasses.replace(resolved, database=database)
        if data_dir is not None:
            resolved = dataclasses.replace(resolved, data_dir=Path(data_dir).expanduser().resolve())
        etl_overrides = {"max_tool_calls": max_tool_calls,
                         "max_tool_calls_per_round": max_tool_calls_per_round,
                         "max_total_tool_calls": max_total_tool_calls}
        etl_overrides = {name: value for name, value in etl_overrides.items() if value is not None}
        if etl_overrides:
            resolved = dataclasses.replace(resolved, etl=dataclasses.replace(resolved.etl, **etl_overrides))
        if privacy is not None:
            resolved = dataclasses.replace(resolved, privacy=privacy)
        self._settings = resolved
        self._router_graph = None
        self._lock = threading.Lock()
        self.sql = SQLAgent(self, build_sql_analyst)
        self.etl = ETLAgent(self, build_etl_analyst)

    @property
    def settings(self) -> Settings:
        return self._settings

    def run(self, question: str) -> RunResult:
        """Route the question to SQL or ETL and return the outcome."""
        text = _question(question)
        with self._lock:
            if self._router_graph is None:
                self._router_graph = build_datavyn(self._settings)
            graph = self._router_graph
        output = graph.invoke({"messages": [HumanMessage(content=text)], "route_response": ""})
        return output["result"]

    def __repr__(self) -> str:
        llm = self._settings.llm
        database = "configured" if self._settings.database is not None else "not configured"
        model = "custom" if llm.custom_model is not None else (llm.model or "per-level or unset")
        return f"DataAgent(provider={llm.provider!r}, model={model!r}, database={database})"
