"""
Deterministic SQL guard for the analytical (read-only) workflow.

This is defence in depth, not the primary control. The primary control is the
read-only database role plus a read-only session (see utils/database.py and
sql/readonly_role.sql). This module exists so that obviously unsafe statements
are rejected before they ever reach the database, and so the decision does not
depend on an LLM.

Rules (conservative: when in doubt, reject):
  * exactly one statement, optionally followed by a single semicolon
  * the statement must start with SELECT or WITH
  * no DML/DDL/DCL/transaction/session keywords, no row-locking clauses,
    no SELECT ... INTO
  * no dangerous server functions (file access, sleep, backend control, dblink)
  * no backslashes or dollar signs (these are the main ways to desynchronise
    a lexer from PostgreSQL's real tokenizer, e.g. E'' strings and $$ quoting)
"""
import re

MAX_QUERY_LENGTH = 5000

_ALLOWED_START = {"SELECT", "WITH"}

_FORBIDDEN_KEYWORDS = {
    # data modification
    "INSERT", "UPDATE", "DELETE", "MERGE", "TRUNCATE", "COPY",
    # schema / privileges
    "CREATE", "ALTER", "DROP", "GRANT", "REVOKE", "REFRESH",
    "REINDEX", "CLUSTER", "VACUUM", "ANALYZE", "IMPORT",
    # procedural / session / transaction control
    "CALL", "DO", "EXECUTE", "PREPARE", "DEALLOCATE", "SET", "RESET",
    "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "START",
    "LOCK", "LISTEN", "NOTIFY", "UNLISTEN", "DISCARD", "LOAD",
    # writing results or taking row locks
    "INTO", "FOR",
}

_FORBIDDEN_FUNCTIONS = {
    "PG_SLEEP", "PG_SLEEP_FOR", "PG_SLEEP_UNTIL",
    "PG_READ_FILE", "PG_READ_BINARY_FILE", "PG_LS_DIR", "PG_STAT_FILE",
    "PG_TERMINATE_BACKEND", "PG_CANCEL_BACKEND", "PG_RELOAD_CONF",
    "PG_ROTATE_LOGFILE",
    "LO_IMPORT", "LO_EXPORT", "LO_CREATE", "LO_UNLINK",
    "DBLINK", "DBLINK_EXEC", "SET_CONFIG",
    "NEXTVAL", "SETVAL",
}

_FORBIDDEN_TOKENS = _FORBIDDEN_KEYWORDS | _FORBIDDEN_FUNCTIONS
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


_IDENT_RE = re.compile(r"\w+")  # Unicode-aware: a non-ASCII letter never splits a name


def referenced_identifiers(query: str) -> set:
    """
    Lower-cased identifiers the query refers to: unquoted words and quoted identifiers.
    String literals and comments are ignored, so a value such as 'email' in a WHERE clause
    does not count as a reference to a column named email.
    """
    quoted: list = []
    code = _mask_literals_and_comments(_strip_code_fences(query), quoted)
    names = {word.lower() for word in _IDENT_RE.findall(code)}
    names.update(name.lower() for name in quoted)
    return names


class UnsafeSQLError(ValueError):
    """Raised when a query is not an allowed read-only SELECT statement."""


def _strip_code_fences(query: str) -> str:
    """LLMs often wrap SQL in ```sql fences; remove them before validation."""
    text = query.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _mask_literals_and_comments(sql: str, quoted_identifiers: list | None = None) -> str:
    """
    Return `sql` with string literals, quoted identifiers and comments replaced
    by spaces, so that only real SQL tokens remain for keyword checks.
    The text of each double-quoted identifier is appended to `quoted_identifiers`
    when a list is given (doubled quotes unescaped).
    Raises UnsafeSQLError on unterminated literals or comments.
    """
    out = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "-" and nxt == "-":                      # line comment
            end = sql.find("\n", i)
            end = n if end == -1 else end
            out.append(" ")
            i = end
        elif ch == "/" and nxt == "*":                    # block comment (non-nesting)
            end = sql.find("*/", i + 2)
            if end == -1:
                raise UnsafeSQLError("Unterminated block comment.")
            out.append(" ")
            i = end + 2
        elif ch in ("'", '"'):                            # string literal / quoted identifier
            quote = ch
            j = i + 1
            text = []
            while True:
                if j >= n:
                    raise UnsafeSQLError("Unterminated quoted text.")
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:  # doubled quote = escaped
                        text.append(quote)
                        j += 2
                        continue
                    break
                text.append(sql[j])
                j += 1
            if quote == '"' and quoted_identifiers is not None:
                quoted_identifiers.append("".join(text))
            out.append(" ")
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_readonly_select(query) -> str:
    """
    Validate that `query` is a single read-only SELECT (or WITH ... SELECT).

    Returns the normalised query (fences and trailing semicolon removed).
    Raises UnsafeSQLError with a human-readable reason otherwise.
    """
    if not isinstance(query, str) or not query.strip():
        raise UnsafeSQLError("Query is empty.")
    if len(query) > MAX_QUERY_LENGTH:
        raise UnsafeSQLError(f"Query exceeds {MAX_QUERY_LENGTH} characters.")
    if any(ord(c) < 32 and c not in "\n\r\t" for c in query):
        raise UnsafeSQLError("Query contains control characters.")
    if "\\" in query or "$" in query:
        raise UnsafeSQLError("Backslashes and dollar signs are not allowed in queries.")

    text = _strip_code_fences(query)
    if text.endswith(";"):
        text = text[:-1].rstrip()

    quoted: list = []
    code = _mask_literals_and_comments(text, quoted)

    # A quoted identifier is not a keyword, but PostgreSQL still runs "pg_sleep"(1) as a call
    # to pg_sleep. So a quoted name that equals a forbidden keyword or function is rejected too.
    for name in quoted:
        if not name.strip():
            raise UnsafeSQLError("Empty quoted identifier.")
        if "\x00" in name:
            raise UnsafeSQLError("Quoted identifier contains a NUL character.")
        if name.strip().upper() in _FORBIDDEN_TOKENS:
            raise UnsafeSQLError("A quoted identifier names a forbidden keyword or function.")

    if ";" in code:
        raise UnsafeSQLError("Multiple statements are not allowed.")

    tokens = [t.upper() for t in _WORD_RE.findall(code)]
    if not tokens:
        raise UnsafeSQLError("Query contains no SQL statement.")
    if tokens[0] not in _ALLOWED_START:
        raise UnsafeSQLError("Only SELECT queries are allowed.")

    forbidden = sorted({t for t in tokens if t in _FORBIDDEN_TOKENS})
    if forbidden:
        raise UnsafeSQLError(
            "Query contains forbidden keyword(s): " + ", ".join(forbidden) + "."
        )

    return text
