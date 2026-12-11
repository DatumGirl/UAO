"""Wraps a sync or async Python function. Used for tests and simple tools."""
from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable

from ..types import AgentRequest, AgentResult, AgentSpec


class CallableAdapter:
    def __init__(self, spec: AgentSpec, fn: Callable[[AgentRequest], Any]) -> None:
        self.spec = spec
        self._fn = fn

    async def invoke(self, request: AgentRequest) -> AgentResult:
        if inspect.iscoroutinefunction(self._fn):
            out = await self._fn(request)
        else:
            out = await asyncio.to_thread(self._fn, request)
            if inspect.isawaitable(out):
                out = await out
        if isinstance(out, AgentResult):
            return out
        return AgentResult(ok=True, output="" if out is None else str(out))
