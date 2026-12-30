"""
Configuration for the framework.

Nothing here reads files or environment variables at import time. Build a
Settings object with settings_from_env() or construct one directly. A .env file
is loaded only when an entry point calls load_env_file() explicitly.
"""
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

LEVELS = ("low", "medium", "high")

_DB_VARS = ("host", "database", "user", "password")


class LLMConfigurationError(ValueError):
    """Invalid or incomplete LLM configuration. Messages name settings and variables, never their values."""


def load_env_file(path: str | os.PathLike = ".env") -> bool:
    """Explicitly load variables from a .env file. Existing environment variables win."""
    return load_dotenv(path, override=False)


def default_data_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    """Folder for extracted and transformed files. Defaults to ./data in the working directory."""
    env = os.environ if env is None else env
    override = (env.get("DATA_AGENT_DATA_DIR") or "").strip()
    return Path(override).expanduser().resolve() if override else (Path.cwd() / "data").resolve()


@dataclass(frozen=True)
class LLMSettings:
    """
    Chat model configuration. Every field is optional except the provider, which
    defaults to "openai" for backward compatibility.

    Model precedence for a level: model_<level> > model. There is no built-in
    default model for any provider: one of them must be set, unless `custom_model`
    is given. `custom_model` bypasses provider construction entirely: pass any
    LangChain chat model instance that supports invoke, bind_tools and
    with_structured_output.
    """
    provider: str = "openai"
    model: Optional[str] = None
    model_low: Optional[str] = None
    model_medium: Optional[str] = None
    model_high: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    temperature: Optional[float] = None
    timeout: Optional[float] = None
    reasoning_effort: Optional[str] = None   # OpenAI provider only; defaults to "none"
    custom_model: Any = field(default=None, repr=False, compare=False, hash=False)

    def model_for(self, level: str) -> str:
        level = str(level).lower()
        if level not in LEVELS:
            raise LLMConfigurationError(f"Unsupported Level:{level}")
        explicit = {"low": self.model_low, "medium": self.model_medium, "high": self.model_high}[level]
        name = explicit or self.model
        if not name:
            raise LLMConfigurationError(
                f"No model configured for provider '{self.provider}' at level '{level}'. Set "
                f"DATA_AGENT_LLM_MODEL (or DATA_AGENT_MODEL_{level.upper()}), pass LLMSettings(model=...), "
                f"or inject a custom_model."
            )
        return name


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)

    def as_psycopg2_kwargs(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
        }


DEFAULT_MAX_TOOL_CALLS = 10


@dataclass(frozen=True)
class ETLSettings:
    """
    ETL behaviour. max_tool_calls is the number of tool-call rounds one ETL request
    may use. When the model asks for more, the request stops with the
    'tool_limit_exceeded' status and no further tool runs.
    """
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS

    def __post_init__(self):
        if isinstance(self.max_tool_calls, bool) or not isinstance(self.max_tool_calls, int) \
                or self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a whole number of at least 1.")


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    database: Optional[DatabaseSettings] = None
    data_dir: Path = field(default_factory=default_data_dir)
    etl: ETLSettings = field(default_factory=ETLSettings)


def database_from_env(env: Optional[Mapping[str, str]] = None) -> Optional[DatabaseSettings]:
    """
    Build database settings from host/port/database/user/password.
    Returns None when none are set. Raises RuntimeError naming the missing
    variables (never their values) when only some are set.
    """
    env = os.environ if env is None else env
    if not any(env.get(name) for name in _DB_VARS):
        return None
    missing = [name for name in _DB_VARS if not env.get(name)]
    if missing:
        raise RuntimeError(
            "Missing required database environment variables: "
            + ", ".join(missing)
            + ". Set them in .env (see .env.example)."
        )
    try:
        port = int(env.get("port", "5432"))
    except ValueError:
        raise RuntimeError("The 'port' environment variable must be an integer.") from None
    return DatabaseSettings(
        host=env["host"],
        port=port,
        dbname=env["database"],
        user=env["user"],
        password=env["password"],
    )


def get_db_config(env: Optional[Mapping[str, str]] = None) -> dict:
    """psycopg2 connection parameters, read from the environment."""
    db = database_from_env(env)
    if db is None:
        raise RuntimeError(
            "Missing required database environment variables: "
            + ", ".join(_DB_VARS)
            + ". Set them in .env (see .env.example)."
        )
    return db.as_psycopg2_kwargs()


def require_database(settings: Settings) -> DatabaseSettings:
    if settings.database is None:
        raise RuntimeError("No database is configured. Provide Settings.database or the database variables.")
    return settings.database


def _optional_float(env: Mapping[str, str], name: str) -> Optional[float]:
    raw = (env.get(name) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise LLMConfigurationError(f"{name} must be a number.") from None


def settings_from_env(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Build Settings from environment variables. Does not read .env; see load_env_file()."""
    env = os.environ if env is None else env
    llm = LLMSettings(
        provider=(env.get("DATA_AGENT_LLM_PROVIDER") or "openai").strip().lower(),
        model=env.get("DATA_AGENT_LLM_MODEL") or None,
        model_low=env.get("DATA_AGENT_MODEL_LOW") or None,
        model_medium=env.get("DATA_AGENT_MODEL_MEDIUM") or None,
        model_high=env.get("DATA_AGENT_MODEL_HIGH") or None,
        api_key=env.get("DATA_AGENT_LLM_API_KEY") or None,
        base_url=env.get("DATA_AGENT_LLM_BASE_URL") or None,
        temperature=_optional_float(env, "DATA_AGENT_LLM_TEMPERATURE"),
        timeout=_optional_float(env, "DATA_AGENT_LLM_TIMEOUT"),
    )
    raw_limit = (env.get("DATA_AGENT_ETL_MAX_TOOL_CALLS") or "").strip()
    try:
        max_tool_calls = int(raw_limit) if raw_limit else DEFAULT_MAX_TOOL_CALLS
        etl = ETLSettings(max_tool_calls=max_tool_calls)
    except ValueError:
        raise LLMConfigurationError("DATA_AGENT_ETL_MAX_TOOL_CALLS must be a whole number of at least 1.") from None
    return Settings(llm=llm, database=database_from_env(env), data_dir=default_data_dir(env), etl=etl)
