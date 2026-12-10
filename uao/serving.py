"""MLflow ResponsesAgent wrapper for Databricks Model Serving.

predict() is synchronous while the graph and the Postgres pool are async, so the
wrapper owns one background event loop for the life of the process.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any, Awaitable, Callable

from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

from .orchestrator import Orchestrator
from .types import RunResult, RunStatus


def _last_user_text(request: ResponsesAgentRequest) -> str:
    for item in reversed(request.input or []):
        d = item if isinstance(item, dict) else item.model_dump()
        if d.get("role") != "user":
            continue
        content = d.get("content")
        if isinstance(content, str):
            return content
        parts = [
            p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("text")
        ]
        return "\n".join(parts)
    return ""


def _text(result: RunResult) -> str:
    if result.status is RunStatus.COMPLETED:
        return result.answer or ""
    if result.status is RunStatus.AWAITING_APPROVAL:
        p = result.pending_approval or {}
        return (
            f"Approval required: agent '{p.get('agent')}' ({p.get('side_effect')}) wants to run:\n"
            f"{p.get('instructions')}\n\nReason: {p.get('supervisor_reason')}\n"
            f"Untrusted content in this run: {p.get('tainted_by_untrusted_content')}\n"
            f"Answer with custom_inputs.approval for thread_id {result.thread_id} "
            f"and approval_id {p.get('approval_id')}."
        )
    return f"Run ended {result.status.value}: {result.stop_reason}"


class OrchestratorResponsesAgent(ResponsesAgent):
    """Pass an Orchestrator, or an async factory that builds one on the wrapper's
    loop (needed when the checkpointer owns an async connection pool)."""

    def __init__(
        self,
        orchestrator: Orchestrator | None = None,
        factory: Callable[[], Awaitable[Orchestrator]] | None = None,
    ) -> None:
        if (orchestrator is None) == (factory is None):
            raise ValueError("pass exactly one of orchestrator or factory")
        self._orch = orchestrator
        self._factory = factory
        self._loop = asyncio.new_event_loop()
        self._lock = threading.Lock()
        threading.Thread(target=self._loop.run_forever, name="uao-loop", daemon=True).start()

    def _submit(self, coro: Awaitable[Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _orchestrator(self) -> Orchestrator:
        with self._lock:
            if self._orch is None:
                self._orch = self._submit(self._factory())
            return self._orch

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        orch = self._orchestrator()
        ci = dict(request.custom_inputs or {})
        approval = ci.get("approval")
        if approval is not None:
            if not ci.get("thread_id") or not isinstance(approval, dict):
                raise ValueError("an approval answer needs thread_id and an approval object")
            result = self._submit(
                orch.resume(
                    ci["thread_id"],
                    approved=approval.get("approved") is True,
                    approver=approval.get("approver") or "",
                    note=approval.get("note") or "",
                    approval_id=approval.get("approval_id"),
                )
            )
        else:
            result = self._submit(
                orch.run(
                    _last_user_text(request),
                    thread_id=ci.get("thread_id"),
                    context=ci.get("context"),
                )
            )
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=_text(result), id=uuid.uuid4().hex)],
            custom_outputs={
                "status": result.status.value,
                "thread_id": result.thread_id,
                "run_id": result.run_id,
                "stop_reason": result.stop_reason,
                "pending_approval": result.pending_approval,
                "steps": result.steps,
                "tokens": result.tokens,
                "cost_usd": result.cost_usd,
            },
        )
