"""Fake agents and builders shared by the tests."""
from __future__ import annotations

from typing import Any

from uao import AgentRegistry, AgentRequest, AgentResult, AgentSpec, Orchestrator, SideEffect
from uao.supervisor import ScriptedSupervisor
from uao.tracing import MemoryTracer


class FakeAgent:
    """Counts calls. `behaviour` is a return value, an exception, or a callable."""

    def __init__(self, name: str, side_effect: SideEffect = SideEffect.READ,
                 behaviour: Any = "ok", **spec: Any) -> None:
        self.spec = AgentSpec(name=name, description=f"{name} agent",
                              side_effect=side_effect, **spec)
        self.behaviour = behaviour
        self.calls: list[AgentRequest] = []

    async def invoke(self, request: AgentRequest) -> Any:
        self.calls.append(request)
        b = self.behaviour
        if callable(b):
            b = b(request)
            if hasattr(b, "__await__"):
                b = await b
        if isinstance(b, BaseException):
            raise b
        if isinstance(b, str):
            return AgentResult(ok=True, output=b)
        return b


def delegate(agent: str, instructions: str = "do the thing") -> dict[str, Any]:
    return {"action": "delegate", "agent": agent, "instructions": instructions, "reason": "needed"}


def finish(answer: str = "done") -> dict[str, Any]:
    return {"action": "finish", "final_answer": answer, "reason": "complete"}


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def build(script: list[Any], *agents: FakeAgent, **kw: Any):
    reg = AgentRegistry()
    for a in agents:
        reg.register(a)
    sup = script if hasattr(script, "decide") else ScriptedSupervisor(script)
    tracer = kw.pop("tracer", None) or MemoryTracer()
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    orch = Orchestrator(reg, sup, tracer=tracer, sleep=kw.pop("sleep", fake_sleep), **kw)
    return orch, sup, tracer, sleeps
