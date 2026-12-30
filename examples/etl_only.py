"""
ETL only: extract a public JSON API to CSV. Needs an LLM but no database.

Setup: copy .env.example to .env and set DATA_AGENT_LLM_PROVIDER, DATA_AGENT_LLM_MODEL
and the provider's API key. This example calls a paid LLM API when run.

Run from the project root:
    PYTHONPATH=src python examples/etl_only.py
"""
from data_agent import DataAgent, load_env_file

load_env_file()  # explicit: the library never reads .env by itself

agent = DataAgent()
result = agent.etl.run(
    "Extract the users from https://jsonplaceholder.typicode.com/users "
    "and save them as csv in the folder extract"
)

print("success:", result.success, "| status:", result.status)
print(result.message)
for operation in result.operations:
    print(f"  {operation.operation}: success={operation.success} "
          f"rows={operation.record_count} file={operation.output_path}")
