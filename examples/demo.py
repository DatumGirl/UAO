"""Offline end-to-end run with an approval. No API key or network needed.

    python examples/demo.py
"""
import asyncio

from uao import AgentRegistry, AgentSpec, Orchestrator, RunStatus, SideEffect
from uao.adapters import CallableAdapter
from uao.supervisor import ScriptedSupervisor
from uao.tracing import MemoryTracer


async def main() -> None:
    reg = AgentRegistry()
    reg.register(CallableAdapter(
        AgentSpec(name="log-reader", description="Reads job logs.", side_effect=SideEffect.READ),
        lambda req: "Job 'nightly_load' failed: cluster ran out of memory at stage 14.",
    ))
    reg.register(CallableAdapter(
        AgentSpec(name="job-restarter", description="Restarts a job with new settings.",
                  side_effect=SideEffect.WRITE),
        lambda req: "Restarted 'nightly_load' with 2x driver memory. Run id 8841.",
    ))
    supervisor = ScriptedSupervisor([
        {"action": "delegate", "agent": "log-reader",
         "instructions": "Find why nightly_load failed.", "reason": "Need the cause first."},
        {"action": "delegate", "agent": "job-restarter",
         "instructions": "Restart nightly_load with double driver memory.",
         "reason": "The failure was out-of-memory."},
        {"action": "finish", "final_answer": "nightly_load ran out of memory; restarted with 2x driver memory.",
         "reason": "Cause found and fix applied."},
    ])
    tracer = MemoryTracer()
    orch = Orchestrator(reg, supervisor, tracer=tracer)

    result = await orch.run("Why did the nightly job fail? Fix it.", thread_id="demo-001")
    print("status:", result.status.value)
    assert result.status is RunStatus.AWAITING_APPROVAL
    req = result.pending_approval
    print(f"approval needed: {req['agent']} ({req['side_effect']}) -> {req['instructions']}")

    result = await orch.resume("demo-001", approved=True, approver="oncall@example.com",
                               approval_id=req["approval_id"], note="confirmed with owner")
    print("status:", result.status.value)
    print("answer:", result.answer)
    print("events:", [e["event"] for e in tracer.events])


if __name__ == "__main__":
    asyncio.run(main())
