"""Supervisors: a model call that returns one structured decision per turn."""
from __future__ import annotations

import inspect
from importlib import resources
from typing import Any

from .graph import TransientModelError
from .render import render_history, render_roster
from .types import AgentSpec, SupervisorTurn

__all__ = ["AnthropicSupervisor", "ScriptedSupervisor", "ROUTE_TOOL", "TransientModelError"]

ROUTE_TOOL: dict[str, Any] = {
    "name": "route",
    "description": "Return the single next decision for this run.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["delegate", "finish", "escalate"]},
            "agent": {"type": "string", "description": "Required for delegate."},
            "instructions": {
                "type": "string",
                "description": "Required for delegate. Self-contained sub-task.",
            },
            "final_answer": {"type": "string", "description": "Required for finish."},
            "reason": {"type": "string", "description": "Why this decision. Always required."},
        },
        "required": ["action", "reason"],
    },
}


def load_prompt(agents: list[AgentSpec]) -> str:
    text = resources.files("uao").joinpath("prompts/supervisor.md").read_text(encoding="utf-8")
    return text.replace("{roster}", render_roster(agents))


class AnthropicSupervisor:
    """Calls the Anthropic Messages API with one forced `route` tool.

    pricing maps model -> (USD per million input tokens, USD per million output
    tokens). No prices are hardcoded: without it, cost is reported as zero.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        fallback_model: str | None = "claude-haiku-5-5",
        max_tokens: int = 2000,
        pricing: dict[str, tuple[float, float]] | None = None,
        client: Any | None = None,
    ) -> None:
        import anthropic  # imported here so the core does not need anthropic

        self._anthropic = anthropic
        self.model = model
        self.fallback_model = fallback_model
        self.max_tokens = max_tokens
        self.pricing = pricing or {}
        self.client = client if client is not None else anthropic.AsyncAnthropic()

    def _is_transient(self, exc: Exception) -> bool:
        a = self._anthropic
        if isinstance(exc, (a.APIConnectionError, a.RateLimitError, a.InternalServerError)):
            return True
        return isinstance(exc, a.APIStatusError) and getattr(exc, "status_code", 0) >= 500

    async def decide(
        self, task: str, history: list[dict[str, Any]], agents: list[AgentSpec]
    ) -> SupervisorTurn:
        system = load_prompt(agents)
        user = f"## Task\n{task}\n\n## History\n{render_history(history)}"
        models = [self.model] + ([self.fallback_model] if self.fallback_model else [])
        last: Exception | None = None
        for model in models:
            try:
                msg = await self.client.messages.create(
                    model=model,
                    max_tokens=self.max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    tools=[ROUTE_TOOL],
                    tool_choice={"type": "tool", "name": "route"},
                )
            except Exception as exc:
                if not self._is_transient(exc):
                    raise  # auth, bad request: never retried
                last = exc
                continue
            return self._turn(msg, model)
        raise TransientModelError(f"{type(last).__name__}: {last}")

    def _turn(self, msg: Any, model: str) -> SupervisorTurn:
        decision = None
        for block in getattr(msg, "content", None) or []:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "route":
                decision = block.input
                break
        usage = getattr(msg, "usage", None)
        tin = int(getattr(usage, "input_tokens", 0) or 0)
        tout = int(getattr(usage, "output_tokens", 0) or 0)
        cost = 0.0
        if model in self.pricing:
            pin, pout = self.pricing[model]
            cost = (tin * pin + tout * pout) / 1_000_000
        return SupervisorTurn(
            decision=decision, input_tokens=tin, output_tokens=tout, cost_usd=cost, model=model
        )


class ScriptedSupervisor:
    """Replays a list of decisions, exceptions or callables. For tests and dry runs.

    Each item is a decision dict, a SupervisorTurn, an Exception (raised), or a
    callable `(task, history, agents)` returning any of those. When the script
    runs out it escalates.
    """

    def __init__(
        self, script: list[Any], tokens_per_turn: int = 0, cost_per_turn: float = 0.0
    ) -> None:
        self._script = list(script)
        self._tokens = tokens_per_turn
        self._cost = cost_per_turn
        self.calls = 0
        self.seen_histories: list[list[dict[str, Any]]] = []

    async def decide(
        self, task: str, history: list[dict[str, Any]], agents: list[AgentSpec]
    ) -> SupervisorTurn:
        self.calls += 1
        self.seen_histories.append(history)
        item: Any = (
            self._script.pop(0)
            if self._script
            else {"action": "escalate", "reason": "script exhausted"}
        )
        if callable(item) and not isinstance(item, BaseException):
            item = item(task, history, agents)
            if inspect.isawaitable(item):
                item = await item
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, SupervisorTurn):
            return item
        return SupervisorTurn(
            decision=item, input_tokens=self._tokens, cost_usd=self._cost, model="scripted"
        )
