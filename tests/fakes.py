"""
Offline test doubles shared by the execution-reliability tests.

ScriptedModel stands in for a LangChain chat model (injected through
LLMSettings(custom_model=...)). FakeConnection stands in for a psycopg2
connection (patched at psycopg2.connect). No test using these makes a network call.
"""
from langchain_core.messages import AIMessage

from data_agent.models.schema import RouterSchema, TransformSpec


class ScriptedModel:
    """
    Each call consumes the next scripted reply:
      * invoke(prompt)            -> next text in text_replies (used by the SQL nodes)
      * bind_tools(...).invoke()  -> next AIMessage in tool_turns, else a plain final answer
      * with_structured_output    -> RouterSchema(route) for the router, `plan` for TransformSpec
    Every prompt is recorded in `prompts` so tests can check what the model was asked.
    """

    def __init__(self, route="etl", text_replies=(), tool_turns=(), plan=None, final_etl_text="final answer"):
        self.route = route
        self.text_replies = list(text_replies)
        self.tool_turns = list(tool_turns)
        self.plan = plan
        self.final_etl_text = final_etl_text
        self.prompts = []

    def invoke(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        text = self.text_replies.pop(0) if self.text_replies else "final answer"
        return AIMessage(content=text)

    def bind_tools(self, tools, **kwargs):
        model = self

        class _Bound:
            def invoke(self, prompt, *args, **kwargs):
                model.prompts.append(prompt)
                if model.tool_turns:
                    return model.tool_turns.pop(0)
                return AIMessage(content=model.final_etl_text)

        return _Bound()

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Structured:
            def invoke(self, prompt, *args, **kwargs):
                model.prompts.append(prompt)
                if schema is RouterSchema:
                    return RouterSchema(answer=model.route, comments="")
                if schema is TransformSpec and model.plan is not None:
                    return model.plan
                raise AssertionError(f"unscripted structured output for {schema.__name__}")

        return _Structured()


class FakeCursor:
    """Answers schema-introspection queries with one table and runs user queries against the scripted rows."""

    def __init__(self, connection):
        self.connection = connection
        self.description = None
        self._rows = []

    def execute(self, query, *args, **kwargs):
        self.connection.executed.append(query)
        if not isinstance(query, str):          # psycopg2.sql composed: sample-data queries
            self._rows = []
            return
        if "information_schema" in query and self.connection.schema_error is not None:
            raise self.connection.schema_error
        if "information_schema.tables" in query:
            self._rows = [("users",)]
            return
        if "information_schema.columns" in query:
            self._rows = [("id", "integer")]
            return
        if self.connection.execute_error is not None:
            raise self.connection.execute_error
        self.description = [(name,) for name in self.connection.columns]
        self._rows = list(self.connection.rows)

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows

    def fetchmany(self, size):
        rows, self._rows = self._rows[:size], self._rows[size:]
        return rows

    def close(self):
        pass


class FakeConnection:
    def __init__(self, rows=(), columns=("id",), execute_error=None, schema_error=None):
        self.rows = list(rows)
        self.columns = list(columns)
        self.execute_error = execute_error
        self.schema_error = schema_error
        self.executed = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def set_session(self, readonly=True):
        pass

    def rollback(self):
        pass

    def close(self):
        self.closed = True
