"""
DATA_AGENT: a self-hosted framework for natural-language SQL and ETL.

    from data_agent import DataAgent

Importing this package reads no configuration, opens no connection and creates no
LLM client. Those happen on first use.
"""
from data_agent.cli import main
from data_agent.client import DataAgent, ETLAgent, SQLAgent
from data_agent.config import (
    DatabaseSettings,
    ETLSettings,
    LLMConfigurationError,
    LLMSettings,
    Settings,
    load_env_file,
    settings_from_env,
)
from data_agent.models.results import RunResult, SQLResult
from data_agent.utils.tool_result import ToolResult

__all__ = [
    "DataAgent",
    "SQLAgent",
    "ETLAgent",
    "Settings",
    "LLMSettings",
    "DatabaseSettings",
    "ETLSettings",
    "LLMConfigurationError",
    "RunResult",
    "SQLResult",
    "ToolResult",
    "settings_from_env",
    "load_env_file",
    "main",
]
