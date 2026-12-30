"""
SQL only: ask a question of your PostgreSQL database. Needs an LLM and database settings.

Setup: in .env set the LLM variables and host, port, database, user and password.
This example calls a paid LLM API and reads your database when run.

Run from the project root:
    PYTHONPATH=src python examples/sql_only.py
"""
from data_agent import DataAgent, load_env_file

load_env_file()  # explicit: the library never reads .env by itself

agent = DataAgent()
result = agent.sql.run("How many users are there?")

print("success:", result.success, "| status:", result.status)
print(result.message)
