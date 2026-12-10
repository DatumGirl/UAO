"""Wraps a compiled LangGraph graph, or any object with `ainvoke`."""
from __future__ import annotations

from typing import Any, Callable

from ..types import AgentRequest, AgentResult, AgentSpec


def _default_input(request: AgentRequest) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": request.instructions}]}


def _default_output(state: Any) -> str:
    if isinstance(state, dict) and state.get("messages"):
        last = state["messages"][-1]
        content = last.get("content") if isinstance(last, dict) else getattr(last, "content", last)
        return content if isinstance(content, str) else str(content)
    return state if isinstance(state, str) else str(state)


class LangGraphAdapter:
    """The idempotency key is used as the subgraph thread id, so a retried call
    lands on the same checkpoint thread when the subgraph has a checkpointer."""

    def __init__(
        self,
        spec: AgentSpec,
        graph: Any,
        build_input: Callable[[AgentRequest], Any] = _default_input,
        parse_output: Callable[[Any], str] = _default_output,
    ) -> None:
        if not callable(getattr(graph, "ainvoke", None)):
            raise ValueError("graph must expose ainvoke")
        self.spec = spec
        self._graph = graph
        self._build_input = build_input
        self._parse_output = parse_output

    async def invoke(self, request: AgentRequest) -> AgentResult:
        config = {"configurable": {"thread_id": request.idempotency_key}}
        state = await self._graph.ainvoke(self._build_input(request), config=config)
        return AgentResult(
            ok=True,
            output=self._parse_output(state),
            metadata={"thread_id": request.idempotency_key},
        )
