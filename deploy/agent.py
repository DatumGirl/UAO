"""Models-from-code entry point for Databricks Model Serving.

NOT YET RUN against a workspace. See "To verify in a workspace" in the README.

Environment:
  ANTHROPIC_API_KEY        required  supervisor and Claude Agent SDK agents
  UAO_PG_URI               required  Postgres/Lakebase connection string for checkpoints
  UAO_SUPERVISOR_MODEL     default claude-sonnet-5-5
  UAO_FALLBACK_MODEL       default claude-haiku-5-5
  UAO_APPROVAL_TIMEOUT_S   default 3600
"""
import os

import mlflow

from uao import AgentRegistry, AgentSpec, ApprovalPolicy, Orchestrator, SideEffect
from uao.adapters import ClaudeAgentSDKAdapter
from uao.serving import OrchestratorResponsesAgent
from uao.supervisor import AnthropicSupervisor
from uao.tracing import MlflowTracer


def build_registry() -> AgentRegistry:
    """Replace with your agents. One READ example is registered so the endpoint starts."""
    reg = AgentRegistry()
    reg.register(
        ClaudeAgentSDKAdapter(
            AgentSpec(
                name="investigator",
                description="Reads the workspace and reports findings.",
                side_effect=SideEffect.READ,
                framework="claude-agent-sdk",
                max_cost_usd=0.5,
            ),
            system_prompt="Investigate and report. Never modify anything.",
            allowed_tools=["Read", "Glob", "Grep"],
        )
    )
    return reg


async def build_orchestrator() -> Orchestrator:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        os.environ["UAO_PG_URI"],
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    saver = AsyncPostgresSaver(pool)
    await saver.setup()
    return Orchestrator(
        build_registry(),
        AnthropicSupervisor(
            model=os.environ.get("UAO_SUPERVISOR_MODEL", "claude-sonnet-5-5"),
            fallback_model=os.environ.get("UAO_FALLBACK_MODEL", "claude-haiku-5-5"),
        ),
        policy=ApprovalPolicy(
            approval_timeout_s=float(os.environ.get("UAO_APPROVAL_TIMEOUT_S", "3600"))
        ),
        tracer=MlflowTracer(),
        checkpointer=saver,
    )


mlflow.models.set_model(OrchestratorResponsesAgent(factory=build_orchestrator))
