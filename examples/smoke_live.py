"""One live run: real Anthropic supervisor, one real READ-only Claude Agent SDK agent.

NOT YET RUN. Needs ANTHROPIC_API_KEY and the Claude Code runtime the SDK uses.
It costs real money (bounded below at about $1) and reads the current directory.

    ANTHROPIC_API_KEY=... python examples/smoke_live.py
"""
import asyncio
import os
import sys

from uao import AgentRegistry, AgentSpec, Budget, Orchestrator, SideEffect
from uao.adapters import ClaudeAgentSDKAdapter
from uao.supervisor import AnthropicSupervisor
from uao.tracing import JsonlTracer


async def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY first.")
        return 2
    reg = AgentRegistry()
    reg.register(ClaudeAgentSDKAdapter(
        AgentSpec(name="investigator", side_effect=SideEffect.READ,
                  framework="claude-agent-sdk", max_cost_usd=0.5, timeout_s=180,
                  description="Reads files in the working directory and reports findings."),
        system_prompt="Investigate and report. Never modify anything.",
        allowed_tools=["Read", "Glob", "Grep"], max_turns=10))
    orch = Orchestrator(reg, AnthropicSupervisor(),
                        budget=Budget(max_steps=4, max_cost_usd=1.0),
                        tracer=JsonlTracer("uao-smoke.jsonl"))
    result = await orch.run("List the Python packages this repository depends on, "
                            "according to pyproject.toml.")
    print("status:", result.status.value)
    print("answer:", result.answer or result.stop_reason)
    print(f"steps={result.steps} tokens={result.tokens} (trace in uao-smoke.jsonl)")
    return 0 if result.status.value == "completed" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
