"""Approval policy, hard rules and budgets. All deterministic; none of it is prompt text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .types import AgentRequest, AgentSpec, SideEffect

HardRule = Callable[[AgentSpec, AgentRequest], "str | None"]


@dataclass
class ApprovalPolicy:
    require_approval: frozenset[SideEffect] = frozenset(
        {SideEffect.WRITE, SideEffect.DESTRUCTIVE}
    )
    approval_timeout_s: float = 3600
    hard_rules: list[HardRule] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.require_approval = frozenset(self.require_approval)

    def needs_approval(self, spec: AgentSpec) -> bool:
        return spec.side_effect in self.require_approval

    def check_hard_rules(self, spec: AgentSpec, request: AgentRequest) -> str | None:
        """Return a block reason, or None. A rule that raises counts as a block."""
        for rule in self.hard_rules:
            name = getattr(rule, "__name__", "rule")
            try:
                reason = rule(spec, request)
            except Exception as exc:  # fail closed
                return f"hard rule {name!r} raised {type(exc).__name__}; blocked"
            if reason:
                return str(reason)
        return None


@dataclass(frozen=True)
class Budget:
    """Placeholder defaults. Reset them from real traces."""

    max_steps: int = 12
    max_tokens: int = 400_000
    max_cost_usd: float = 5.00
    max_active_s: float = 600
    max_repairs: int = 2
    max_consecutive_failures: int = 3
    max_identical_delegations: int = 2
