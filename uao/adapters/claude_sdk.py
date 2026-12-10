"""One Claude Agent SDK session per delegation, with least privilege set in code."""
from __future__ import annotations

from typing import Any, Callable

from ..types import AgentRequest, AgentResult, AgentSpec, SideEffect

MUTATING_TOOLS = frozenset({"Write", "Edit", "MultiEdit", "NotebookEdit", "Bash"})


class ClaudeAgentSDKAdapter:
    """MCP tools cannot be classified automatically: an agent allowed an MCP tool
    that writes must be declared WRITE or DESTRUCTIVE by whoever registers it."""

    def __init__(
        self,
        spec: AgentSpec,
        *,
        system_prompt: str,
        allowed_tools: list[str],
        model: str | None = None,
        max_turns: int = 20,
        cwd: str | None = None,
        mcp_servers: dict[str, Any] | None = None,
        extra_disallowed_tools: list[str] | None = None,
        query_fn: Callable[..., Any] | None = None,
    ) -> None:
        if spec.side_effect is SideEffect.READ:
            bad = sorted(MUTATING_TOOLS.intersection(allowed_tools))
            if bad:
                raise ValueError(
                    f"READ agent {spec.name!r} cannot be allowed mutating tools: {bad}. "
                    "Declare it WRITE or DESTRUCTIVE, or remove them."
                )
        self.spec = spec
        self.system_prompt = system_prompt
        self.allowed_tools = list(allowed_tools)
        self.model = model
        self.max_turns = max_turns
        self.cwd = cwd
        self.mcp_servers = mcp_servers
        self.extra_disallowed_tools = list(extra_disallowed_tools or [])
        self._query_fn = query_fn  # injectable: tests use a fake session

    def option_kwargs(self) -> dict[str, Any]:
        disallowed = set(self.extra_disallowed_tools)
        if self.spec.side_effect is SideEffect.READ:
            disallowed |= MUTATING_TOOLS  # second lock
        kwargs: dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "allowed_tools": list(self.allowed_tools),
            "disallowed_tools": sorted(disallowed),
            "permission_mode": "dontAsk",  # anything not allowed is denied, no prompt
            "setting_sources": [],  # host settings files cannot widen permissions
            "max_turns": self.max_turns,
        }
        if self.spec.max_cost_usd is not None:
            kwargs["max_budget_usd"] = self.spec.max_cost_usd
        if self.model:
            kwargs["model"] = self.model
        if self.cwd:
            kwargs["cwd"] = self.cwd
        if self.mcp_servers:
            kwargs["mcp_servers"] = self.mcp_servers
        return kwargs

    async def invoke(self, request: AgentRequest) -> AgentResult:
        from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

        run_query = self._query_fn or query
        options = ClaudeAgentOptions(**self.option_kwargs())
        prompt = request.instructions
        if request.context:
            prompt += f"\n\nRun context:\n{request.context}"
        final: Any = None
        async for message in run_query(prompt=prompt, options=options):
            if isinstance(message, ResultMessage):
                final = message
        if final is None:
            return AgentResult(ok=False, error="session ended without a ResultMessage")
        usage = final.usage or {}
        tin = sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        meta = {
            "session_id": final.session_id,
            "num_turns": final.num_turns,
            "subtype": final.subtype,
            "idempotency_key": request.idempotency_key,
            "permission_denials": len(final.permission_denials or []),
        }
        common = dict(
            input_tokens=tin,
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(final.total_cost_usd or 0.0),
            metadata=meta,
        )
        if final.is_error:
            return AgentResult(ok=False, error=final.result or final.subtype, **common)
        return AgentResult(ok=True, output=final.result or "", **common)
