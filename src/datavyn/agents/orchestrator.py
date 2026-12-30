from langgraph.graph import StateGraph, START, END

from datavyn.agents.etl_analyst import build_etl_analyst, etl_input
from datavyn.agents.sql_analyst import build_sql_analyst, sql_input
from datavyn.config import Settings, settings_from_env
from datavyn.models.results import build_run_result
from datavyn.models.schema import DataAgentSchema, RouterSchema
from datavyn.utils.llm_pick import pick_llm


def build_datavyn(settings: Settings | None = None):
    """
    Compile the top-level router graph for the given configuration.

    Nothing is created at import time. The LLM, database connection and sub-agent
    graphs are only used when a request runs. Pass `settings` explicitly when
    embedding the framework; with no argument, settings come from the environment.
    """
    settings = settings or settings_from_env()
    etl_analyst = build_etl_analyst(settings)
    sql_analyst = build_sql_analyst(settings)

    # --------------Langgraph--------------------------------
    # Every node returns only what it adds: the router's answer, new messages, or
    # the final result. Returning the whole state would re-append the message history.
    def route_node(state: DataAgentSchema):
        message = state.messages[-1].content
        llm_router = pick_llm("high", settings.llm).with_structured_output(RouterSchema)
        route_response_dict = llm_router.invoke(message).model_dump()
        return {"route_response": route_response_dict['answer']}

    def etl_node(state: DataAgentSchema):
        message = state.messages[-1].content
        sent = etl_input(message)
        response = etl_analyst.invoke(sent)
        # The sub-graph returns its input followed by what it produced; keep only the latter.
        return {"messages": response['messages'][len(sent['messages']):],
                "tool_call_limit_reached": response.get("tool_call_limit_reached", False),
                "tool_limit_reason": response.get("tool_limit_reason", "")}

    def sql_node(state: DataAgentSchema):
        message = state.messages[-1].content
        response = sql_analyst.invoke(sql_input(message))
        return {"messages": response['messages'], "sql_result": response.get('sql_result')}

    def finalize(state: DataAgentSchema):
        """Decide the request's outcome in the core, so every caller gets the same answer."""
        return {"result": build_run_result(state.messages, state.route_response, state.sql_result,
                                           tool_call_limit_reached=state.tool_call_limit_reached,
                                           tool_limit_reason=state.tool_limit_reason or None)}

    def route_edge(state: DataAgentSchema) -> str:
        if state.route_response == "sql":
            return "sql_node"
        elif state.route_response == "etl":
            return "etl_node"
        raise ValueError(f"Invalid route response:{state.route_response}")

    graph = StateGraph(DataAgentSchema)
    graph.add_node("route_node", route_node)
    graph.add_node("etl_node", etl_node)
    graph.add_node("sql_node", sql_node)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "route_node")
    graph.add_conditional_edges("route_node", route_edge, {"sql_node": "sql_node", "etl_node": "etl_node"})
    graph.add_edge("sql_node", "finalize")
    graph.add_edge("etl_node", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
