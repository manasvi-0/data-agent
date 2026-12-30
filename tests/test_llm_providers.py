"""
Offline tests for provider selection, configuration validation, custom model
injection, caching and missing optional dependencies. No test calls a provider
over the network: constructed clients are inspected, and graph tests use a
scripted fake model.
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from data_agent.config import LLMConfigurationError, LLMSettings, Settings  # noqa: E402
from data_agent.models.schema import RouterSchema  # noqa: E402
from data_agent.utils import llm_pick  # noqa: E402
from data_agent.utils.llm_pick import clear_model_cache, pick_llm  # noqa: E402

SECRET = "sk-test-SECRET-VALUE-12345"


class _ScriptedModel:
    """Duck-typed chat model. Scripts answers for the three calls the agents make."""

    def __init__(self, route="etl"):
        self.route = route
        self.invocations = []

    def invoke(self, prompt, *args, **kwargs):
        self.invocations.append(("invoke", prompt))
        return AIMessage(content="final answer")

    def bind_tools(self, tools, **kwargs):
        self.invocations.append(("bind_tools", len(tools)))
        return self

    def with_structured_output(self, schema, **kwargs):
        outer = self

        class _Structured:
            def invoke(self, prompt, *a, **k):
                outer.invocations.append(("structured", schema.__name__))
                if schema is RouterSchema:
                    return RouterSchema(answer=outer.route, comments="")
                raise AssertionError(f"unexpected schema {schema}")

        return _Structured()


class ProviderSelectionTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_openai_builds_chat_openai_with_configured_model(self):
        from langchain_openai import ChatOpenAI

        model = pick_llm("high", LLMSettings(provider="openai", model="my-model", api_key=SECRET))
        self.assertIsInstance(model, ChatOpenAI)
        self.assertEqual(model.model_name, "my-model")
        self.assertEqual(model.reasoning_effort, "none")

    def test_anthropic_builds_chat_anthropic(self):
        from langchain_anthropic import ChatAnthropic

        model = pick_llm("high", LLMSettings(provider="anthropic", model="claude-x", api_key=SECRET))
        self.assertIsInstance(model, ChatAnthropic)
        self.assertEqual(model.model, "claude-x")

    def test_google_builds_chat_google(self):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = pick_llm("high", LLMSettings(provider="google", model="gemini-x", api_key=SECRET))
        self.assertIsInstance(model, ChatGoogleGenerativeAI)

    def test_openai_compatible_requires_base_url(self):
        with self.assertRaisesRegex(LLMConfigurationError, "requires a base URL"):
            pick_llm("high", LLMSettings(provider="openai-compatible", model="m", api_key=SECRET))

    def test_openai_compatible_with_base_url_uses_custom_endpoint(self):
        from langchain_openai import ChatOpenAI

        model = pick_llm("high", LLMSettings(
            provider="openai-compatible", model="local-model",
            api_key=SECRET, base_url="http://localhost:8000/v1",
        ))
        self.assertIsInstance(model, ChatOpenAI)
        self.assertEqual(model.openai_api_base, "http://localhost:8000/v1")

    def test_unsupported_provider_is_rejected(self):
        with self.assertRaisesRegex(LLMConfigurationError, "Unsupported LLM provider 'mistral'"):
            pick_llm("high", LLMSettings(provider="mistral", model="m", api_key=SECRET))

    def test_provider_name_is_case_insensitive(self):
        from langchain_anthropic import ChatAnthropic

        model = pick_llm("high", LLMSettings(provider="Anthropic", model="claude-x", api_key=SECRET))
        self.assertIsInstance(model, ChatAnthropic)


class ParameterValidationTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_base_url_rejected_for_google(self):
        with self.assertRaisesRegex(LLMConfigurationError, "base_url is not supported for provider 'google'"):
            pick_llm("high", LLMSettings(provider="google", model="g", api_key=SECRET,
                                         base_url="https://example.invalid"))

    def test_reasoning_effort_rejected_for_anthropic(self):
        with self.assertRaisesRegex(LLMConfigurationError, "reasoning_effort is not supported"):
            pick_llm("high", LLMSettings(provider="anthropic", model="c", api_key=SECRET,
                                         reasoning_effort="low"))

    def test_anthropic_without_model_has_no_default(self):
        with self.assertRaisesRegex(LLMConfigurationError, "No model configured"):
            pick_llm("high", LLMSettings(provider="anthropic", api_key=SECRET))

    def test_timeout_and_temperature_are_passed_when_supported(self):
        from langchain_anthropic import ChatAnthropic

        model = pick_llm("high", LLMSettings(provider="anthropic", model="c", api_key=SECRET,
                                             temperature=0.2, timeout=30))
        self.assertIsInstance(model, ChatAnthropic)
        self.assertEqual(model.temperature, 0.2)
        self.assertEqual(model.default_request_timeout, 30)


class ApiKeyTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_missing_key_names_variables_without_leaking_values(self):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(LLMConfigurationError) as ctx:
                pick_llm("high", LLMSettings(provider="anthropic", model="c"))
        message = str(ctx.exception)
        self.assertIn("DATA_AGENT_LLM_API_KEY", message)
        self.assertIn("ANTHROPIC_API_KEY", message)

    def test_provider_env_fallback_is_used(self):
        from langchain_google_genai import ChatGoogleGenerativeAI

        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": SECRET}):
            model = pick_llm("high", LLMSettings(provider="google", model="g"))
        self.assertIsInstance(model, ChatGoogleGenerativeAI)

    def test_openai_compatible_needs_explicit_key(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(LLMConfigurationError, "DATA_AGENT_LLM_API_KEY"):
                pick_llm("high", LLMSettings(provider="openai-compatible", model="m",
                                             base_url="http://localhost:1/v1"))

    def test_settings_repr_never_contains_key(self):
        settings = LLMSettings(provider="openai", model="m", api_key=SECRET)
        self.assertNotIn(SECRET, repr(settings))

    def test_error_messages_never_contain_key(self):
        try:
            pick_llm("high", LLMSettings(provider="mistral", model="m", api_key=SECRET))
        except LLMConfigurationError as exc:
            self.assertNotIn(SECRET, str(exc))


class ModelSelectionTests(unittest.TestCase):
    def test_per_level_models_are_chosen(self):
        settings = LLMSettings(provider="anthropic", api_key=SECRET,
                               model_low="low-m", model_medium="med-m", model_high="high-m")
        self.assertEqual(settings.model_for("low"), "low-m")
        self.assertEqual(settings.model_for("medium"), "med-m")
        self.assertEqual(settings.model_for("high"), "high-m")

    def test_single_model_applies_to_all_levels(self):
        settings = LLMSettings(provider="anthropic", api_key=SECRET, model="one")
        for level in ("low", "medium", "high"):
            self.assertEqual(settings.model_for(level), "one")

    def test_per_level_overrides_single_model(self):
        settings = LLMSettings(provider="anthropic", api_key=SECRET, model="one", model_high="two")
        self.assertEqual(settings.model_for("high"), "two")
        self.assertEqual(settings.model_for("low"), "one")

    def test_openai_has_no_default_model(self):
        settings = LLMSettings(provider="openai", api_key=SECRET)
        with self.assertRaisesRegex(LLMConfigurationError, "DATA_AGENT_LLM_MODEL"):
            settings.model_for("high")

    def test_pick_llm_without_model_fails_clearly(self):
        with self.assertRaisesRegex(LLMConfigurationError, "No model configured"):
            pick_llm("low", LLMSettings(provider="openai", api_key=SECRET))

    def test_other_providers_have_no_default_model(self):
        settings = LLMSettings(provider="google", api_key=SECRET)
        with self.assertRaisesRegex(LLMConfigurationError, "No model configured"):
            settings.model_for("high")


class CustomModelInjectionTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_custom_model_is_returned_without_provider_construction(self):
        custom = _ScriptedModel()
        with mock.patch.object(llm_pick, "_import_chat_class") as importer:
            model = pick_llm("high", LLMSettings(provider="anthropic", custom_model=custom))
        self.assertIs(model, custom)
        importer.assert_not_called()

    def test_custom_model_missing_methods_is_rejected(self):
        class NotAModel:
            def invoke(self, prompt):
                return None

        with self.assertRaisesRegex(LLMConfigurationError, "missing: bind_tools, with_structured_output"):
            pick_llm("high", LLMSettings(custom_model=NotAModel()))


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_same_configuration_returns_same_instance(self):
        s = LLMSettings(provider="anthropic", model="c", api_key=SECRET)
        self.assertIs(pick_llm("high", s), pick_llm("high", s))

    def test_different_model_returns_different_instance(self):
        a = pick_llm("high", LLMSettings(provider="anthropic", model="a", api_key=SECRET))
        b = pick_llm("high", LLMSettings(provider="anthropic", model="b", api_key=SECRET))
        self.assertIsNot(a, b)

    def test_cache_key_stores_key_fingerprint_not_secret(self):
        pick_llm("high", LLMSettings(provider="anthropic", model="c", api_key=SECRET))
        flat = repr(list(llm_pick._cache.keys()))
        self.assertNotIn(SECRET, flat)

    def test_clear_model_cache_forces_rebuild(self):
        s = LLMSettings(provider="anthropic", model="c", api_key=SECRET)
        first = pick_llm("high", s)
        clear_model_cache()
        self.assertIsNot(first, pick_llm("high", s))


class MissingDependencyTests(unittest.TestCase):
    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_missing_provider_package_names_the_extra(self):
        with mock.patch.dict(sys.modules, {"langchain_anthropic": None}):
            with self.assertRaises(LLMConfigurationError) as ctx:
                pick_llm("high", LLMSettings(provider="anthropic", model="c", api_key=SECRET))
        self.assertIn("pip install 'data-agent[anthropic]'", str(ctx.exception))

    def test_missing_openai_package_names_the_extra(self):
        with mock.patch.dict(sys.modules, {"langchain_openai": None}):
            with self.assertRaises(LLMConfigurationError) as ctx:
                pick_llm("high", LLMSettings(provider="openai", model="m", api_key=SECRET))
        self.assertIn("data-agent[openai]", str(ctx.exception))


class AgentGraphWithInjectedModelTests(unittest.TestCase):
    """Structured output and tool calling exercised through the real graph."""

    def setUp(self):
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_etl_route_runs_through_injected_model(self):
        from data_agent.agents.data_agent import build_data_agent

        model = _ScriptedModel(route="etl")
        settings = Settings(llm=LLMSettings(custom_model=model), database=None,
                            data_dir=PROJECT_ROOT / "tests")
        graph = build_data_agent(settings)
        result = graph.invoke({"messages": [HumanMessage(content="load nothing")], "route_response": ""})
        kinds = [kind for kind, _ in model.invocations]
        self.assertIn("structured", kinds)   # router used with_structured_output
        self.assertIn("bind_tools", kinds)   # ETL analyst bound its tools
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
