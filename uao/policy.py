"""Approval policy, hard rules and budgets. All deterministic; none of it is prompt text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .types import AgentRequest, AgentSpec, SideEffect

HardRule = Callable[[AgentSpec, AgentRequest], "str | None"]
# (approver, approval request) -> denial reason, or None to allow.
Authorizer = Callable[[str, dict], "str | None"]


def role_authorizer(allowed: dict[SideEffect, set[str]]) -> Authorizer:
    """Authorizer from a map of side-effect class -> approvers allowed for it.
    A class missing from the map has no allowed approvers. This checks who MAY
    approve; proving the approver is who they claim to be is still the caller's job."""
    table = {SideEffect(k).value: {a.strip().lower() for a in v} for k, v in allowed.items()}

    def authorize(approver: str, request: dict) -> str | None:
        if approver.strip().lower() in table.get(request["side_effect"], set()):
            return None
        return f"{approver!r} may not approve {request['side_effect']} actions"

    return authorize


@dataclass
class ApprovalPolicy:
    require_approval: frozenset[SideEffect] = frozenset(
        {SideEffect.WRITE, SideEffect.DESTRUCTIVE}
    )
    approval_timeout_s: float = 3600
    hard_rules: list[HardRule] = field(default_factory=list)
    authorize: Authorizer | None = None
    # Shadow mode: side-effect agents never run and nobody is asked. The proposal
    # is recorded and traced so humans can compare it with what they actually did.
    shadow: bool = False

    def __post_init__(self) -> None:
        self.require_approval = frozenset(self.require_approval)

    def needs_approval(self, spec: AgentSpec) -> bool:
        return spec.side_effect in self.require_approval

    def check_authorized(self, approver: str, request: dict) -> str | None:
        """Return a denial reason, or None. An authorizer that raises denies."""
        if self.authorize is None:
            return None
        try:
            reason = self.authorize(approver, request)
        except Exception as exc:  # fail closed
            return f"authorizer raised {type(exc).__name__}; denied"
        return str(reason) if reason else None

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
