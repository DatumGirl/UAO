"""Public entry point: start a run, resume after approval, read a run."""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Awaitable, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import build_graph, recursion_limit
from .policy import ApprovalPolicy, Budget
from .registry import AgentRegistry
from .tracing import NullTracer, Tracer
from .types import RunResult, RunStatus, Supervisor


SWEEPER = "system:approval-sweeper"


class Orchestrator:
    def __init__(
        self,
        registry: AgentRegistry,
        supervisor: Supervisor,
        *,
        policy: ApprovalPolicy | None = None,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
        checkpointer: Any | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if len(registry) == 0:
            raise ValueError("registry is empty: register at least one agent")
        self.registry = registry
        self.budget = budget or Budget()
        self.policy = policy or ApprovalPolicy()
        self.tracer = tracer or NullTracer()
        self._clock = clock
        self._graph = build_graph(
            registry=registry,
            supervisor=supervisor,
            policy=self.policy,
            budget=self.budget,
            tracer=self.tracer,
            clock=clock,
            sleep=sleep,
        ).compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
        self._checkpointer = self._graph.checkpointer

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit(self.budget),
        }

    async def run(
        self, task: str, thread_id: str | None = None, context: dict[str, Any] | None = None
    ) -> RunResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        thread_id = thread_id or uuid.uuid4().hex
        config = self._config(thread_id)
        if (await self._graph.aget_state(config)).values:
            raise ValueError(f"thread_id {thread_id!r} already has a run; one thread is one run")
        run_id = uuid.uuid4().hex
        self.tracer.emit(
            "run_start", run_id=run_id, thread_id=thread_id, task=task,
            agents=self.registry.names(),
        )
        initial = {
            "run_id": run_id, "task": task, "context": context or {},
            "history": [], "approvals": [], "decision": None, "pending": None,
            "approved_step": None, "steps": 0, "tokens": 0, "cost_usd": 0.0,
            "active_s": 0.0, "repairs": 0, "failures": 0, "tainted": False,
            "status": None, "stop_reason": None, "answer": None,
        }
        await self._graph.ainvoke(initial, config)
        return await self._result(thread_id)

    async def resume(
        self,
        thread_id: str,
        approved: bool,
        approver: str,
        note: str = "",
        approval_id: str | None = None,
    ) -> RunResult:
        config = self._config(thread_id)
        snap = await self._graph.aget_state(config)
        if not snap.values or "approval" not in (snap.next or ()):
            raise ValueError(f"thread {thread_id!r} is not awaiting approval")
        answer = {
            "approved": approved, "approver": approver, "note": note,
            "approval_id": approval_id,
        }
        await self._graph.ainvoke(Command(resume=answer), config)
        return await self._result(thread_id)

    async def get(self, thread_id: str) -> RunResult | None:
        snap = await self._graph.aget_state(self._config(thread_id))
        if not snap.values:
            return None
        return self._to_result(thread_id, snap)

    async def expire(self, thread_id: str) -> RunResult | None:
        """Close one approval request if its window has passed. Returns the new
        result, or None when the thread is not paused or has not expired yet."""
        snap = await self._graph.aget_state(self._config(thread_id))
        if not snap.values or "approval" not in (snap.next or ()):
            return None
        pending = snap.values.get("pending") or {}
        if self._clock() <= pending.get("expires_at", float("inf")):
            return None
        return await self.resume(
            thread_id, approved=False, approver=SWEEPER,
            note="approval window expired with no answer",
            approval_id=pending.get("approval_id"),
        )

    async def sweep(self, thread_ids: list[str] | None = None) -> list[RunResult]:
        """Expire every overdue approval. Run this from a scheduled job.
        With no thread_ids, every thread in the checkpointer is scanned."""
        if thread_ids is None:
            seen: dict[str, None] = {}
            async for item in self._checkpointer.alist(None):
                seen.setdefault(item.config["configurable"]["thread_id"], None)
            thread_ids = list(seen)
        out = []
        for tid in thread_ids:
            result = await self.expire(tid)
            if result is not None:
                out.append(result)
        return out

    async def _result(self, thread_id: str) -> RunResult:
        return self._to_result(thread_id, await self._graph.aget_state(self._config(thread_id)))

    @staticmethod
    def _to_result(thread_id: str, snap: Any) -> RunResult:
        v = snap.values
        pending = None
        stop_reason = v.get("stop_reason")
        if "approval" in (snap.next or ()):
            status, pending = RunStatus.AWAITING_APPROVAL, v.get("pending")
        elif v.get("status"):
            status = RunStatus(v["status"])
        else:
            status = RunStatus.FAILED
            stop_reason = "run did not reach a terminal state (process stopped mid-run?)"
        return RunResult(
            run_id=v["run_id"], thread_id=thread_id, status=status,
            answer=v.get("answer"), stop_reason=stop_reason, pending_approval=pending,
            history=list(v.get("history") or []), steps=v.get("steps", 0),
            tokens=v.get("tokens", 0), cost_usd=v.get("cost_usd", 0.0),
        )
