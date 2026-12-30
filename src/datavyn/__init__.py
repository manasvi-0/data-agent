"""
datavyn: a self-hosted framework for natural-language SQL and ETL.

    from datavyn import DataAgent

Importing this package reads no configuration, opens no connection and creates no
LLM client. Those happen on first use.
"""
from datavyn.cli import main
from datavyn.client import DataAgent, ETLAgent, SQLAgent
from datavyn.config import (
    DatabaseSettings,
    ETLSettings,
    LLMConfigurationError,
    LLMSettings,
    PrivacySettings,
    Settings,
    load_env_file,
    settings_from_env,
)
from datavyn.models.results import RunResult, SQLResult
from datavyn.utils.tool_result import ToolResult

__all__ = [
    "DataAgent",
    "SQLAgent",
    "ETLAgent",
    "Settings",
    "LLMSettings",
    "DatabaseSettings",
    "ETLSettings",
    "PrivacySettings",
    "LLMConfigurationError",
    "RunResult",
    "SQLResult",
    "ToolResult",
    "settings_from_env",
    "load_env_file",
    "main",
]
