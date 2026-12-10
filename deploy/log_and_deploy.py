"""Log the orchestrator to Unity Catalog and deploy it to Model Serving.

NOT YET RUN against a workspace. Run from a Databricks notebook or job:

    python deploy/log_and_deploy.py --uc-model main.agents.uao --secret-scope uao
"""
import argparse
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uc-model", required=True, help="catalog.schema.model")
    ap.add_argument("--secret-scope", required=True)
    args = ap.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    with mlflow.start_run():
        info = mlflow.pyfunc.log_model(
            name="uao",
            python_model=str(ROOT / "deploy" / "agent.py"),
            code_paths=[str(ROOT / "uao")],
            pip_requirements=[
                "langgraph>=1.3,<2", "pydantic>=2.13,<3", "anthropic>=2.19,<3",
                "claude-agent-sdk>=0.2.172", "mlflow>=3.18,<4",
                "langgraph-checkpoint-postgres>=3.3", "psycopg[binary,pool]>=3.3",
            ],
            registered_model_name=args.uc_model,
        )

    from databricks import agents

    scope = args.secret_scope
    agents.deploy(
        args.uc_model,
        info.registered_model_version,
        environment_vars={
            "ANTHROPIC_API_KEY": f"{{{{secrets/{scope}/anthropic_api_key}}}}",
            "UAO_PG_URI": f"{{{{secrets/{scope}/pg_uri}}}}",
        },
    )


if __name__ == "__main__":
    main()
