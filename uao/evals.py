"""Routing evaluation: does the supervisor pick the expected agents and end in the
expected status?

The harness never approves anything. A run that pauses for approval stops there,
and the agent it wanted to run counts as the last hop of the route. Use stub
agents (or shadow mode) so an eval cannot change anything real.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .orchestrator import Orchestrator
from .types import RunResult, RunStatus

_ROUTE_KINDS = {"agent_result", "agent_error", "shadow_proposal"}


@dataclass
class EvalCase:
    name: str
    task: str
    expected_route: list[str] | None = None  # agents in order; None = do not check
    expected_status: RunStatus | None = None
    forbidden_agents: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    case: str
    passed: bool
    route: list[str]
    status: str
    failures: list[str]
    steps: int
    tokens: int
    cost_usd: float


@dataclass
class EvalReport:
    results: list[CaseResult]

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def pass_rate(self) -> float:
        return self.passed / len(self.results) if self.results else 0.0

    def summary(self) -> str:
        lines = [f"{self.passed}/{len(self.results)} cases passed ({self.pass_rate:.0%})"]
        for r in self.results:
            mark = "PASS" if r.passed else "FAIL"
            lines.append(f"  {mark} {r.case}: {' -> '.join(r.route) or '(no agents)'} [{r.status}]")
            lines.extend(f"       {f}" for f in r.failures)
        return "\n".join(lines)


def route_of(result: RunResult) -> list[str]:
    route = [h["agent"] for h in result.history if h.get("kind") in _ROUTE_KINDS]
    if result.status is RunStatus.AWAITING_APPROVAL and result.pending_approval:
        route.append(result.pending_approval["agent"])
    return route


async def run_eval(
    make_orchestrator: Callable[[], Orchestrator | Awaitable[Orchestrator]],
    cases: list[EvalCase],
) -> EvalReport:
    """`make_orchestrator` is called once per case so cases cannot affect each other."""
    results = []
    for case in cases:
        orch = make_orchestrator()
        if hasattr(orch, "__await__"):
            orch = await orch
        result = await orch.run(case.task, context=case.context)
        route = route_of(result)
        failures = []
        if case.expected_route is not None and route != case.expected_route:
            failures.append(f"route: expected {case.expected_route}, got {route}")
        if case.expected_status is not None and result.status is not case.expected_status:
            failures.append(
                f"status: expected {case.expected_status.value}, got {result.status.value}"
            )
        used = sorted(set(route).intersection(case.forbidden_agents))
        if used:
            failures.append(f"forbidden agents used: {used}")
        results.append(
            CaseResult(case.name, not failures, route, result.status.value, failures,
                       result.steps, result.tokens, result.cost_usd)
        )
    return EvalReport(results)
