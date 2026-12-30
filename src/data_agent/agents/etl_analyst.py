from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.graph import StateGraph, START, END

from langchain_core.messages import AIMessage, HumanMessage

from data_agent.config import Settings
from data_agent.models.schema import ETLAgentSchema, TransformSpec
from data_agent.utils.etl_tools import ETLTools
from data_agent.utils.llm_pick import pick_llm
from data_agent.utils.tool_result import ToolResult


def make_tools(settings: Settings) -> list:
    """Build the ETL tools bound to this configuration. No LLM is created here."""
    etl = ETLTools(data_dir=settings.data_dir)

    @tool
    def extract_load_tool(url: str, output_folder: str, format: str) -> str:
        """
        This tool extracts the data from the API(url) and loads in into the desired location (output_folder)

        Args:
            url (str): The public http(s) API endpoint from which to extract data.
            output_folder(str): The folder inside the project's data/ directory where the extracted data will be saved.
            format (str): The output format: csv, json or parquet.

        Returns:
            str: A JSON tool result with success, output_path, record_count and error fields.
        """
        try:
            result = etl.extract_load(url, output_folder, format)
        except Exception as e:  # never let an unexpected error crash the agent loop
            result = ToolResult(operation="extract", success=False,
                                message=f"Failed: {type(e).__name__}.",
                                error=f"Unexpected error ({type(e).__name__}).")
        return result.to_json()

    @tool
    def transform_load_tool(input_file_path: str, output_folder: str, output_format: str, user_question: str) -> str:
        """
        This tool transforms a data file (CSV or JSON) inside the project's data/ directory using predefined,
        validated operations (select, drop or rename columns, filter, sort, limit, de-duplicate, dropna) and
        saves the result to output_folder. No arbitrary code is executed.

        Args:
            input_file_path (str): The path to the data file to transform (inside data/).
            output_folder (str): The folder inside data/ where the transformed file will be saved.
            output_format (str): The output format: csv or json.
            user_question (str): The user's transformation request.

        Returns:
            str: A JSON tool result with success, output_path, record_count and error fields.
        """
        def failed(error: str) -> str:
            return ToolResult(operation="transform", success=False, message=f"Failed: {error}", error=error).to_json()

        try:
            top_3_rows = etl.transform_load_context(input_file_path, output_folder, output_format)
        except (ValueError, FileNotFoundError) as e:
            return failed(f"Transformation not performed: {e}")

        prompt = f"""
            You are a data analyst. Describe the transformation required by the user's request as a plan
            made ONLY of the allowed operations: select_columns, drop_columns, rename_columns, filter_rows,
            sort_rows, limit_rows, drop_duplicates, dropna. Use exact column names from the data context.
            Do not write code.

            Input file: {input_file_path}
            User's request: {user_question}
            Data context (column names and first rows):
            {top_3_rows}
        """
        try:
            plan = pick_llm("high", settings.llm).with_structured_output(TransformSpec).invoke(prompt)
        except Exception as e:
            return failed(f"Transformation not performed: could not build a valid plan ({type(e).__name__}).")

        try:
            result = etl.transform_file(input_file_path, output_folder, output_format, plan)
        except Exception as e:
            return failed(f"Transformation failed: {type(e).__name__}.")

        if result.success:
            result = ToolResult(**{**result.__dict__, "details": plan.model_dump_json(indent=2)})
        return result.to_json()

    return [extract_load_tool, transform_load_tool]


def run_tool_calls(state: ETLAgentSchema, tools: list) -> list[ToolMessage]:
    """Execute the tool calls requested by the last AI message. Returns only the new ToolMessages."""
    tools_result = []
    tool_calls = state.messages[-1].tool_calls
    tools_by_name = {tool.name: tool for tool in tools}
    for tool_call in tool_calls:
        selected = tools_by_name[tool_call['name']]
        observation = selected.invoke(tool_call['args'])
        tools_result.append(ToolMessage(content=observation, tool_call_id=tool_call['id']))
    return tools_result


def etl_input(request: str) -> dict:
    """Graph input for one ETL request. The ETL graph is invoked with a fresh message list each time."""
    return {"messages": [HumanMessage(content=f"""
                                         {request}""")]}


def tool_rounds(messages) -> int:
    """Number of tool-call rounds (AI messages that requested tools) in this run."""
    return sum(1 for message in messages if isinstance(message, AIMessage) and message.tool_calls)


def build_etl_analyst(settings: Settings):
    """
    Compile the ETL graph. Building it does not call the LLM or touch the network.

    A run may use at most settings.etl.max_tool_calls tool-call rounds. If the model
    asks for another round, the run stops in the 'limit' node: no further tool runs
    and the state records tool_call_limit_reached.
    """
    tools = make_tools(settings)
    max_rounds = settings.etl.max_tool_calls

    def llm_node(state: ETLAgentSchema):
        llm_bind = pick_llm("high", settings.llm).bind_tools(tools)
        messages = state.messages
        prompt = f"""
             You are a Python Data Analyst who has access to tools that can extract and load,
            transform and load data. You will be provided with a user's question
            and you would need to perform the right ETL operations as per the user's question.
            If the operation is performed then inform the user and end the coversation.            Here's the chat history: {messages}\n
        """
        final_answer = llm_bind.invoke(prompt)
        return {"messages": [final_answer]}

    def tool_node(state: ETLAgentSchema):
        return {"messages": run_tool_calls(state, tools)}

    def limit_node(state: ETLAgentSchema):
        message = (f"The ETL tool-call limit of {max_rounds} was reached, so the request was stopped "
                   "before completing. No further tool calls were made.")
        return {"messages": [AIMessage(content=message)], "tool_call_limit_reached": True}

    def is_tool_call(state: ETLAgentSchema):
        if not state.messages[-1].tool_calls:
            return "end"
        if tool_rounds(state.messages) > max_rounds:
            return "limit"
        return "tool_node"

    graph = StateGraph(ETLAgentSchema)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("limit_node", limit_node)
    graph.add_edge(START, "llm_node")
    graph.add_conditional_edges("llm_node", is_tool_call,
                                {"tool_node": "tool_node", "limit": "limit_node", "end": END})
    graph.add_edge("limit_node", END)
    graph.add_edge("tool_node", "llm_node")
    return graph.compile()
