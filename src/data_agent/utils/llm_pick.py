"""
Provider factory for chat models.

Provider packages are imported lazily, only when a model of that provider is
first built. A missing optional package produces a clear error naming the extra
to install. No network call happens here: the provider client connects only
when a request is made. Built models are cached so that repeated calls with the
same configuration return the same instance.
"""
import hashlib
import importlib
import os
import threading
from dataclasses import dataclass
from typing import Any, Optional

from data_agent.config import LLMConfigurationError, LLMSettings


@dataclass(frozen=True)
class _ProviderSpec:
    name: str
    module: str              # import path of the provider package
    class_name: str          # chat model class inside that module
    package: str             # PyPI distribution name, used in error messages
    extra: str               # pyproject extra that installs it
    key_env: Optional[str]   # standard environment variable for the API key, if any
    key_arg: str             # constructor argument for the API key
    model_arg: str           # constructor argument for the model name
    timeout_arg: str         # constructor argument for the request timeout
    temperature_arg: str     # constructor argument for temperature
    base_url_arg: Optional[str] = None   # None means base_url is not supported
    reasoning_arg: Optional[str] = None  # None means reasoning_effort is not supported
    base_url_required: bool = False


PROVIDERS: dict[str, _ProviderSpec] = {
    "openai": _ProviderSpec(
        name="openai", module="langchain_openai", class_name="ChatOpenAI",
        package="langchain-openai", extra="openai", key_env="OPENAI_API_KEY",
        key_arg="api_key", model_arg="model", timeout_arg="timeout", temperature_arg="temperature",
        base_url_arg="base_url", reasoning_arg="reasoning_effort",
    ),
    "openai-compatible": _ProviderSpec(
        name="openai-compatible", module="langchain_openai", class_name="ChatOpenAI",
        package="langchain-openai", extra="openai-compatible", key_env=None,
        key_arg="api_key", model_arg="model", timeout_arg="timeout", temperature_arg="temperature",
        base_url_arg="base_url", base_url_required=True,
    ),
    "anthropic": _ProviderSpec(
        name="anthropic", module="langchain_anthropic", class_name="ChatAnthropic",
        package="langchain-anthropic", extra="anthropic", key_env="ANTHROPIC_API_KEY",
        key_arg="api_key", model_arg="model_name", timeout_arg="timeout", temperature_arg="temperature",
        base_url_arg="base_url",
    ),
    "google": _ProviderSpec(
        name="google", module="langchain_google_genai", class_name="ChatGoogleGenerativeAI",
        package="langchain-google-genai", extra="google", key_env="GOOGLE_API_KEY",
        key_arg="api_key", model_arg="model", timeout_arg="request_timeout", temperature_arg="temperature",
    ),
}

_REQUIRED_MODEL_METHODS = ("invoke", "bind_tools", "with_structured_output")

_cache: dict = {}
_cache_lock = threading.Lock()


def supported_providers() -> tuple[str, ...]:
    return tuple(PROVIDERS)


def clear_model_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _provider_spec(name: str) -> _ProviderSpec:
    key = (name or "").strip().lower()
    try:
        return PROVIDERS[key]
    except KeyError:
        raise LLMConfigurationError(
            f"Unsupported LLM provider '{name}'. Supported providers: {', '.join(PROVIDERS)}."
        ) from None


def _resolve_api_key(spec: _ProviderSpec, settings: LLMSettings) -> str:
    key = settings.api_key or (os.environ.get(spec.key_env) if spec.key_env else None)
    if not key:
        hints = ["DATA_AGENT_LLM_API_KEY"] + ([spec.key_env] if spec.key_env else [])
        raise LLMConfigurationError(
            f"Missing API key for provider '{spec.name}'. Set {' or '.join(hints)}, "
            "or pass LLMSettings(api_key=...)."
        )
    return key


def _validate_custom_model(model: Any) -> None:
    missing = [m for m in _REQUIRED_MODEL_METHODS if not callable(getattr(model, m, None))]
    if missing:
        raise LLMConfigurationError(
            "custom_model must be a LangChain chat model that supports "
            f"{', '.join(_REQUIRED_MODEL_METHODS)}; missing: {', '.join(missing)}."
        )


def _import_chat_class(spec: _ProviderSpec):
    try:
        module = importlib.import_module(spec.module)
    except ImportError:
        raise LLMConfigurationError(
            f"Provider '{spec.name}' requires the optional package '{spec.package}'. "
            f"Install it with: pip install 'data-agent[{spec.extra}]'"
        ) from None
    return getattr(module, spec.class_name)


def _build(spec: _ProviderSpec, settings: LLMSettings, level: str, api_key: str):
    if settings.base_url and spec.base_url_arg is None:
        raise LLMConfigurationError(f"base_url is not supported for provider '{spec.name}'.")
    if spec.base_url_required and not settings.base_url:
        raise LLMConfigurationError(
            f"Provider '{spec.name}' requires a base URL. Set DATA_AGENT_LLM_BASE_URL or pass LLMSettings(base_url=...)."
        )
    if settings.reasoning_effort and spec.reasoning_arg is None:
        raise LLMConfigurationError(f"reasoning_effort is not supported for provider '{spec.name}'.")

    kwargs: dict[str, Any] = {
        spec.model_arg: settings.model_for(level),
        spec.key_arg: api_key,
    }
    if settings.base_url:
        kwargs[spec.base_url_arg] = settings.base_url
    if settings.timeout is not None:
        kwargs[spec.timeout_arg] = settings.timeout
    if settings.temperature is not None:
        kwargs[spec.temperature_arg] = settings.temperature
    if spec.reasoning_arg:
        kwargs[spec.reasoning_arg] = settings.reasoning_effort or "none"

    chat_class = _import_chat_class(spec)
    return chat_class(**kwargs)


def pick_llm(level: str, settings: Optional[LLMSettings] = None):
    """
    Return the chat model for a difficulty level ("low", "medium" or "high").

    Resolution order:
      1. settings.custom_model, if set (validated, returned as-is).
      2. The configured provider, with the model chosen by level.

    Raises LLMConfigurationError for an unsupported provider, a missing model,
    a missing API key, an unsupported parameter, or a missing optional package.
    """
    settings = settings or LLMSettings()

    if settings.custom_model is not None:
        _validate_custom_model(settings.custom_model)
        return settings.custom_model

    spec = _provider_spec(settings.provider)
    model_name = settings.model_for(level)
    api_key = _resolve_api_key(spec, settings)

    # The key is hashed so the raw secret is never stored as a cache key.
    fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (spec.name, model_name, fingerprint, settings.base_url,
                 settings.temperature, settings.timeout, settings.reasoning_effort)

    with _cache_lock:
        cached = _cache.get(cache_key)
    if cached is not None:
        return cached

    model = _build(spec, settings, level, api_key)
    with _cache_lock:
        return _cache.setdefault(cache_key, model)
