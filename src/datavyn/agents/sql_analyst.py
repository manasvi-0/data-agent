from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from datavyn.config import Settings, require_database
from datavyn.models.results import SQLResult
from datavyn.models.schema import AgentSchema
from datavyn.utils.database import DatabaseUtil, SchemaUnavailableError
from datavyn.utils.llm_pick import pick_llm
from datavyn.utils.sql_guard import UnsafeSQLError, referenced_identifiers, validate_readonly_select


def _connection_failure(message: str) -> SQLResult:
    return SQLResult(status="connection_error", message=message, error="connection_error")


def sql_input(question: str) -> dict:
    """Graph input for one SQL request. Every field the nodes read is set here."""
    return {
        "messages": [],
        "user_question": f"{question}",
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": "",
        "sql_result": None,
    }


def build_sql_analyst(settings: Settings):
    """
    Compile the SQL graph for this configuration. Building it does not connect to
    the database or call the LLM; those happen when a node runs.

    Every node returns only the fields it changed (and any new messages). Returning
    the whole state would make the message reducer append the history again.
    """

    def _open_database(settings_: Settings) -> tuple[DatabaseUtil | None, SQLResult | None]:
        """Return an open handle, or the connection_error result explaining why there is none."""
        try:
            database = require_database(settings_)
        except RuntimeError:
            return None, _connection_failure("No database is configured for this agent.")
        handle = DatabaseUtil(database.as_psycopg2_kwargs(), sample_rows=settings_.privacy.sample_rows,
                              excluded_columns=settings_.privacy.excluded_columns)
        if handle.connection is None:
            return None, _connection_failure("The database is not available, so the query was not run.")
        return handle, None

    # -------------------------------------- AI Agent Code--------------------------------------

    def curate_ques(state: AgentSchema) -> dict:
        user_question = state.user_question

        llm = pick_llm("low", settings.llm)  # Pick the appropriate LLM based on the level of the question

        response = llm.invoke(f"Curate the following question: {user_question}").content

        return {
            "curated_ques": response,
            "messages": [HumanMessage(content=f"{response}")],  # the curated question, as a new message
        }

    def prompt_query_context(state: AgentSchema) -> dict:
        curated_question = state.curated_ques

        database, failure = _open_database(settings)
        if failure is not None:
            return {"sql_result": failure}

        try:
            schema_info = database.schema_details("public")  # Fetch schema details for the 'public' schema
        except SchemaUnavailableError as e:
            # The raw database error stays in the logs; the LLM never sees it.
            return {"sql_result": SQLResult(status="schema_error", message=str(e), error="schema_error")}

        # Constructing the prompt query for the agent to generate the SQL query
        prompt = f"""
        You are an SQL analyst agent. Your task is to convert the user's natural language
        query into Postgres SQL query that can be executed on the database. You are provided
        with the user's original query and the schema details of the database, including
        table names, column names, data types, and sample data for each table so that
        you can understand the structure of the database and generate an accurate SQL query.
        Unless user explicitly asks for specific number of rows, always limit the output to 10 rows.
        Note - Just generate the SQL query without any explanation or additional text because
        this query will be executed directly on the database. So, the output should be SQL
        ready to be executed without any modifications.

        User's Original Query: {curated_question}

        Database Schema Details:
        {schema_info}

        """

        return {"prompt_query_context": prompt}

    # Generate SQL Query Node
    def generate_sql(state: AgentSchema) -> dict:
        prompt = state.prompt_query_context

        llm = pick_llm("medium", settings.llm)  # Pick the appropriate LLM based on the level of the question

        generated_sql_query = llm.invoke(prompt).content  # Generate the SQL query using the LLM

        return {"generated_sql_query": generated_sql_query}

    # Is safe Node
    # Deterministic check (no LLM). The database role and read-only session are the
    # primary controls; this rejects anything that is not a single read-only SELECT.
    def is_safe_sql(state: AgentSchema) -> dict:
        try:
            query = validate_readonly_select(state.generated_sql_query)
            excluded = sorted(referenced_identifiers(query) & set(settings.privacy.excluded_columns))
            if excluded:
                # Fail closed: a query that names an excluded column never runs.
                raise UnsafeSQLError(f"The query refers to excluded column(s): {', '.join(excluded)}.")
            return {
                "generated_sql_query": query,
                "is_safe": "Yes",
                "comments": "The query is a single read-only SELECT statement.",
            }
        except UnsafeSQLError as e:
            return {
                "is_safe": "No",
                "comments": str(e),
                "sql_result": SQLResult(status="rejected", message=str(e), error="unsafe_sql"),
            }

    # Failure Node: reports rejected, connection and execution failures without calling the LLM
    def report_sql_failure(state: AgentSchema) -> dict:
        result = state.sql_result
        if result is None or result.status == "rejected":
            reason = result.message if result is not None else state.comments
            final_answer = (
                f"The generated SQL query was deemed unsafe to execute. The reason is: {reason}. "
                "Therefore, the SQL query will not be executed."
            )
        else:
            final_answer = result.message
        return {
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
        }

    # Execute SQL Query Node
    def execute_sql(state: AgentSchema) -> dict:
        database, failure = _open_database(settings)
        if failure is not None:
            return {"sql_result": failure}
        return {"sql_result": database.execute_sql(state.generated_sql_query)}

    # Represent the final answer Node (only reached after a successful or empty query)
    def represent_final_answer(state: AgentSchema) -> dict:
        execution_result = state.sql_result.rows
        curated_question = state.curated_ques

        llm = pick_llm("low", settings.llm)

        prompt = f"""
        You are an SQL analyst agent. Your task is to provide a final answer to the user based on the
        execution result of the SQL query and the user's original question. The final answer should be
        concise, clear, and directly address the user's query. Avoid including any SQL code or technical
        details in the final answer. The final answer should be in a user-friendly format that is easy to
        understand. If the execution result is empty or does not provide a clear answer to the user's question, explain this in the final answer. \n
        Here is the execution result: {execution_result} \n
        Here is the user's original question: {curated_question}
        """

        llm_response = llm.invoke(prompt).content  # Get the final answer from the LLM

        return {
            "final_answer": llm_response,
            "messages": [AIMessage(content=f"{llm_response}")],
        }

    # Conditional Edge Functions
    def is_safe_sql_edge(state: AgentSchema) -> str:
        if state.is_safe.lower() == "yes":
            return "execute_sql"
        return "report_sql_failure"

    def prompt_edge(state: AgentSchema) -> str:
        return "report_sql_failure" if state.sql_result is not None else "generate_sql"

    def execute_edge(state: AgentSchema) -> str:
        if state.sql_result is not None and state.sql_result.succeeded:
            return "represent_final_answer"
        return "report_sql_failure"

    # ------------------------------------------- Graph Building -------------------------------------------

    graph = StateGraph(AgentSchema)

    # Nodes
    graph.add_node(curate_ques, name="curate_ques")
    graph.add_node(prompt_query_context, name="prompt_query_context")
    graph.add_node(generate_sql, name="generate_sql")
    graph.add_node(is_safe_sql, name="is_safe_sql")
    graph.add_node(report_sql_failure, name="report_sql_failure")
    graph.add_node(execute_sql, name="execute_sql")
    graph.add_node(represent_final_answer, name="represent_final_answer")

    # Edges
    graph.add_edge(START, "curate_ques")
    graph.add_edge("curate_ques", "prompt_query_context")
    graph.add_conditional_edges("prompt_query_context", prompt_edge,
                                {"generate_sql": "generate_sql", "report_sql_failure": "report_sql_failure"})
    graph.add_edge("generate_sql", "is_safe_sql")
    graph.add_conditional_edges("is_safe_sql", is_safe_sql_edge,
                                {"execute_sql": "execute_sql", "report_sql_failure": "report_sql_failure"})
    graph.add_conditional_edges("execute_sql", execute_edge,
                                {"represent_final_answer": "represent_final_answer",
                                 "report_sql_failure": "report_sql_failure"})
    graph.add_edge("report_sql_failure", END)
    graph.add_edge("represent_final_answer", END)

    return graph.compile()
