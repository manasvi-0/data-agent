"""
Offline demo of the public interface. No API key, database or network is used.

A scripted stand-in model keeps asking the ETL tool to fetch a private address.
The SSRF guard refuses each attempt before any request is made, and the run stops
at the tool-call limit with a structured result.

Run from the project root:
    PYTHONPATH=src python examples/offline_demo.py
"""
import json

from langchain_core.messages import AIMessage

from data_agent import DataAgent
from data_agent.models.schema import RouterSchema


class ScriptedModel:
    """Duck-typed chat model: routes every request to ETL and always asks for the same tool call."""

    def __init__(self):
        self.tool_requests = 0

    def invoke(self, prompt, *args, **kwargs):
        return AIMessage(content="(not used in this demo)")

    def bind_tools(self, tools, **kwargs):
        model = self

        class _Bound:
            def invoke(self, prompt, *args, **kwargs):
                model.tool_requests += 1
                return AIMessage(content="", tool_calls=[{
                    "name": "extract_load_tool",
                    "args": {"url": "http://127.0.0.1/users", "output_folder": "extract", "format": "csv"},
                    "id": f"call-{model.tool_requests}",
                }])

        return _Bound()

    def with_structured_output(self, schema, **kwargs):
        class _Structured:
            def invoke(self, prompt, *args, **kwargs):
                return RouterSchema(answer="etl", comments="")

        return _Structured()


def main() -> int:
    model = ScriptedModel()
    agent = DataAgent(custom_model=model, max_tool_calls=3)
    result = agent.run("Extract the users from http://127.0.0.1/users")

    print(json.dumps({
        "route": result.route,
        "success": result.success,
        "status": result.status,
        "error": result.error,
        "tool_rounds_requested": model.tool_requests,
    }, indent=2))
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
