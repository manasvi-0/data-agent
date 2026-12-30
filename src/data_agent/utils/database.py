import logging

import psycopg2
from psycopg2 import sql

from data_agent.models.results import SQLResult
from data_agent.utils.sql_guard import UnsafeSQLError, validate_readonly_select

logger = logging.getLogger(__name__)

CONNECTION_MESSAGE = "The database is not available, so the query was not run."


class SchemaUnavailableError(RuntimeError):
    """The schema could not be read. The message is safe for users and the LLM; raw database text is never included."""

    def __init__(self):
        super().__init__("The database schema could not be read, so no query was run.")

# Upper bound on rows returned to the LLM, regardless of what the query asks for.
MAX_RESULT_ROWS = 1000
# Server-side guards applied to every connection made by the application.
_SESSION_OPTIONS = (
    "-c default_transaction_read_only=on "
    "-c statement_timeout=15000 "
    "-c idle_in_transaction_session_timeout=15000"
)


class DatabaseUtil:
    """
    Thin wrapper around a psycopg2 connection.

    Every connection is opened as a read-only session. Combined with a
    read-only database role (see sql/readonly_role.sql), this means the
    application cannot modify data even if a malicious query gets past
    utils/sql_guard.py.
    """

    def __init__(self, db_config):
        self.db_config = db_config
        self.connection = None
        try:
            self.connection = psycopg2.connect(
                **db_config,
                connect_timeout=5,
                application_name="data_agent",
                options=_SESSION_OPTIONS,
            )
            self.connection.set_session(readonly=True)
        except psycopg2.Error as e:
            # Do not log the config (it contains the password); log the error class only.
            logger.error("Database connection failed (%s).", type(e).__name__)
            self.connection = None

    def _require_connection(self):
        if self.connection is None:
            raise RuntimeError("Database is not connected.")
        return self.connection

    def schema_details(self, schema_name):
        """Describe the tables in `schema_name`, including a few sample rows."""
        connection = self._require_connection()
        cursor = connection.cursor()
        schema_info_context = f"Database Schema: {schema_name}\n"

        try:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s;",
                (schema_name,),
            )
            tables_list = cursor.fetchall()

            for (table_name,) in tables_list:
                schema_info_context += f"\nTable: {table_name}\n"

                cursor.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s;",
                    (schema_name, table_name),
                )
                for column_name, data_type in cursor.fetchall():
                    schema_info_context += f"  Column: {column_name}, Data Type: {data_type}\n"

                # Identifiers are composed safely rather than f-string interpolated.
                cursor.execute(
                    sql.SQL("SELECT * FROM {}.{} LIMIT 5;").format(
                        sql.Identifier(schema_name), sql.Identifier(table_name)
                    )
                )
                schema_info_context += "  Sample Data:\n"
                for row in cursor.fetchall():
                    schema_info_context += f"    {row}\n"

        except Exception as e:
            # Log the class only: driver messages can contain host, user or other sensitive detail.
            logger.error("Schema retrieval failed (%s).", type(e).__name__)
            raise SchemaUnavailableError() from None
        finally:
            cursor.close()
            connection.rollback()
            connection.close()

        return schema_info_context

    def execute_sql(self, query) -> SQLResult:
        """
        Validate and run a read-only SELECT. Never raises. Returns an SQLResult whose
        status is success, empty, rejected, connection_error or execution_error.
        Raw database error text is logged, not returned, so it cannot leak to users.
        """
        try:
            safe_query = validate_readonly_select(query)
        except UnsafeSQLError as e:
            logger.warning("Rejected SQL query: %s", e)
            return SQLResult(status="rejected", message=str(e), error="unsafe_sql")

        if self.connection is None:
            logger.error("Cannot execute query: database is not connected.")
            return SQLResult(status="connection_error", message=CONNECTION_MESSAGE, error="connection_error")

        connection = self.connection
        cursor = connection.cursor()
        try:
            cursor.execute(safe_query)
            rows = list(cursor.fetchmany(MAX_RESULT_ROWS))
            columns = [column[0] for column in (cursor.description or [])]
        except Exception as e:
            logger.error("Query execution failed (%s).", type(e).__name__)
            connection.rollback()
            return SQLResult(status="execution_error",
                             message=f"The SQL query could not be executed ({type(e).__name__}).",
                             error="execution_error")
        finally:
            cursor.close()
            connection.rollback()  # read-only session: nothing to commit
            connection.close()

        return SQLResult(
            status="success" if rows else "empty",
            columns=columns,
            rows=rows,
            row_count=len(rows),
            message="" if rows else "The query ran and returned no rows.",
        )
