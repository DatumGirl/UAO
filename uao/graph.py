"""The five nodes: supervise, guard, approval, execute, finalize.

The supervisor proposes; this module disposes. No safety property here depends
on prompt text.
"""
from __future__ import annotations

import asyncio
import operator
import uuid
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from .policy import ApprovalPolicy, Budget
from .registry import AgentRegistry
from .tracing import Tracer
from .types import (
    AgentRequest,
    AgentResult,
    Decision,
    RunStatus,
    Supervisor,
    SupervisorTurn,
)


class TransientModelError(Exception):
    """Supervisor failure worth retrying (connection, rate limit, server error)."""


class State(TypedDict, total=False):
    run_id: str
    task: str
    context: dict[str, Any]
    history: Annotated[list[dict[str, Any]], operator.add]
    approvals: Annotated[list[dict[str, Any]], operator.add]
    decision: dict[str, Any] | None
    pending: dict[str, Any] | None
    approved_step: int | None
    steps: int
    tokens: int
    cost_usd: float
    active_s: float
    repairs: int
    failures: int
    tainted: bool
    status: str | None
    stop_reason: str | None
    answer: str | None


SUPERVISOR_BACKOFF_S = (0.5, 1.0)  # waits between the three graph attempts
_DELEGATION_KINDS = {
    "agent_result", "agent_error", "policy_block", "approval_denied", "shadow_proposal",
}


def idempotency_key(run_id: str, step: int) -> str:
    return f"{run_id}:{step}"


def recursion_limit(budget: Budget) -> int:
    return budget.max_steps * 4 + budget.max_repairs + 10


def validate_answer(answer: Any, pending: dict[str, Any], now: float) -> str | None:
    """Return None when the answer approves the pending request, else the denial reason.
    Deny by default: explicit, named, matched and on time."""
    if not isinstance(answer, dict):
        return "malformed approval answer"
    if answer.get("approved") is not True:
        return "not approved"
    approver = answer.get("approver")
    if not isinstance(approver, str) or not approver.strip():
        return "approval without an approver identity"
    supplied = answer.get("approval_id")
    if supplied is not None and supplied != pending["approval_id"]:
        return "approval_id does not match the pending request"
    if now > pending["expires_at"]:
        return "approval arrived after the request expired"
    return None


def build_graph(
    *,
    registry: AgentRegistry,
    supervisor: Supervisor,
    policy: ApprovalPolicy,
    budget: Budget,
    tracer: Tracer,
    clock: Callable[[], float],
    sleep: Callable[[float], Awaitable[None]],
) -> StateGraph:
    def _stop(status: RunStatus, reason: str, **extra: Any) -> dict[str, Any]:
        return {"status": status.value, "stop_reason": reason, "decision": None, **extra}

    def _request(state: State) -> AgentRequest:
        d = state["decision"]
        return AgentRequest(
            run_id=state["run_id"],
            step=state["steps"],
            instructions=d["instructions"],
            context=state.get("context") or {},
            idempotency_key=idempotency_key(state["run_id"], state["steps"]),
        )

    # ------------------------------------------------------------- supervise
    async def supervise(state: State) -> dict[str, Any]:
        run_id = state["run_id"]
        for limit, used, cap in (
            ("max_steps", state["steps"], budget.max_steps),
            ("max_tokens", state["tokens"], budget.max_tokens),
            ("max_cost_usd", state["cost_usd"], budget.max_cost_usd),
            ("max_active_s", state["active_s"], budget.max_active_s),
        ):
            if used >= cap:
                tracer.emit("budget_stop", run_id=run_id, limit=limit, used=used, cap=cap)
                return _stop(RunStatus.BUDGET_EXCEEDED, f"{limit} reached ({used} >= {cap})")

        turn: SupervisorTurn | None = None
        active = 0.0
        latency = 0.0
        attempts = len(SUPERVISOR_BACKOFF_S) + 1
        for attempt in range(1, attempts + 1):
            t0 = clock()
            try:
                turn = await supervisor.decide(
                    state["task"], list(state.get("history") or []), registry.specs()
                )
                latency = clock() - t0
                active += latency
                break
            except TransientModelError as exc:
                active += clock() - t0
                if attempt == attempts:
                    tracer.emit("supervisor_error", run_id=run_id, error=str(exc))
                    return _stop(
                        RunStatus.FAILED,
                        f"supervisor unavailable after {attempts} attempts: {exc}",
                        active_s=state["active_s"] + active,
                    )
                tracer.emit("supervisor_retry", run_id=run_id, attempt=attempt, error=str(exc))
                await sleep(SUPERVISOR_BACKOFF_S[attempt - 1])
            except Exception as exc:  # non-transient: no retry
                active += clock() - t0
                tracer.emit(
                    "supervisor_error", run_id=run_id, error=f"{type(exc).__name__}: {exc}"
                )
                return _stop(
                    RunStatus.FAILED,
                    f"supervisor error: {type(exc).__name__}: {exc}",
                    active_s=state["active_s"] + active,
                )

        step = state["steps"] + 1
        base: dict[str, Any] = {"steps": step, "active_s": state["active_s"] + active}
        if isinstance(turn, SupervisorTurn):
            base["tokens"] = state["tokens"] + turn.input_tokens + turn.output_tokens
            base["cost_usd"] = state["cost_usd"] + turn.cost_usd
            payload, model = turn.decision, turn.model
        else:
            payload, model = None, ""

        error: str | None = None
        decision: Decision | None = None
        try:
            decision = Decision.model_validate(payload)
        except ValidationError as exc:
            error = "; ".join(e["msg"] for e in exc.errors()) or "invalid decision"
        if decision and decision.action == "delegate" and decision.agent not in registry:
            error = (
                f"unknown agent {decision.agent!r}; valid agents: "
                f"{', '.join(registry.names())}"
            )

        if error:
            repairs = state["repairs"] + 1
            tracer.emit("invalid_decision", run_id=run_id, step=step, error=error, repairs=repairs)
            if repairs > budget.max_repairs:
                return {
                    **base,
                    **_stop(
                        RunStatus.ESCALATED,
                        f"supervisor output still invalid after {budget.max_repairs} repairs: {error}",
                    ),
                    "repairs": repairs,
                }
            return {
                **base,
                "repairs": repairs,
                "decision": None,
                "history": [
                    {
                        "kind": "invalid_decision",
                        "step": step,
                        "content": f"Your last output was invalid: {error}. "
                        "Return one valid decision.",
                    }
                ],
            }

        assert decision is not None
        tracer.emit(
            "supervisor_decision",
            run_id=run_id,
            step=step,
            action=decision.action,
            agent=decision.agent,
            reason=decision.reason,
            model=model,
            latency_s=latency,
        )
        if decision.action == "finish":
            return {**base, **_stop(RunStatus.COMPLETED, decision.reason), "answer": decision.final_answer}
        if decision.action == "escalate":
            return {**base, **_stop(RunStatus.ESCALATED, decision.reason)}

        seen = sum(
            1
            for rec in state.get("history") or []
            if rec.get("kind") in _DELEGATION_KINDS
            and rec.get("agent") == decision.agent
            and rec.get("instructions") == decision.instructions
        )
        if seen >= budget.max_identical_delegations:
            tracer.emit("loop_detected", run_id=run_id, step=step, agent=decision.agent)
            return {
                **base,
                **_stop(
                    RunStatus.ESCALATED,
                    f"loop detected: identical delegation to {decision.agent!r} "
                    f"already made {seen} times",
                ),
            }
        return {**base, "decision": decision.model_dump()}

    def after_supervise(state: State) -> str:
        if state.get("status"):
            return "finalize"
        return "guard" if state.get("decision") else "supervise"

    # ----------------------------------------------------------------- guard
    async def guard(state: State) -> dict[str, Any]:
        d = state["decision"]
        spec = registry.get(d["agent"]).spec
        request = _request(state)
        reason = policy.check_hard_rules(spec, request)
        if reason:
            tracer.emit(
                "policy_block", run_id=state["run_id"], step=state["steps"],
                agent=spec.name, reason=reason,
            )
            return {
                "decision": None,
                "history": [
                    {
                        "kind": "policy_block",
                        "step": state["steps"],
                        "agent": spec.name,
                        "instructions": d["instructions"],
                        "content": f"Blocked by policy: {reason}. No approval can override this.",
                    }
                ],
            }
        if not policy.needs_approval(spec):
            return {"pending": None}
        if policy.shadow:
            tracer.emit(
                "shadow_proposal", run_id=state["run_id"], step=state["steps"],
                agent=spec.name, side_effect=spec.side_effect.value,
                instructions=d["instructions"], reason=d["reason"],
                tainted_by_untrusted_content=bool(state.get("tainted")),
            )
            return {
                "decision": None,
                "pending": None,
                "history": [
                    {
                        "kind": "shadow_proposal",
                        "step": state["steps"],
                        "agent": spec.name,
                        "instructions": d["instructions"],
                        "content": "Shadow mode: this action was recorded as a proposal "
                        "and NOT executed. Finish with what you know and say what you "
                        "would have done.",
                    }
                ],
            }
        now = clock()  # written before the interrupt: the window survives restarts
        pending = {
            "approval_id": uuid.uuid4().hex,
            "run_id": state["run_id"],
            "step": state["steps"],
            "agent": spec.name,
            "framework": spec.framework,
            "side_effect": spec.side_effect.value,
            "instructions": d["instructions"],
            "supervisor_reason": d["reason"],
            "tainted_by_untrusted_content": bool(state.get("tainted")),
            "requested_at": now,
            "expires_at": now + policy.approval_timeout_s,
        }
        tracer.emit("approval_requested", **pending)
        return {"pending": pending}

    def after_guard(state: State) -> str:
        if not state.get("decision"):
            return "supervise"
        return "approval" if state.get("pending") else "execute"

    # -------------------------------------------------------------- approval
    async def approval(state: State) -> dict[str, Any]:
        pending = state["pending"]
        answer = interrupt(pending)  # durable pause; resume re-enters this node
        now = clock()
        denial = validate_answer(answer, pending, now)
        ans = answer if isinstance(answer, dict) else {}
        if denial is None:
            denial = policy.check_authorized(ans["approver"], pending)
        record = {
            **pending,
            "approved": denial is None,
            "approver": ans.get("approver") if isinstance(ans.get("approver"), str) else None,
            "note": ans.get("note") if isinstance(ans.get("note"), str) else "",
            "resolved_at": now,
            "denial_reason": denial,
        }
        tracer.emit("approval_resolved", **record)
        if denial is None:
            return {"approvals": [record], "approved_step": pending["step"]}
        note = f" Approver note: {record['note']}" if record["note"] else ""
        return {
            "approvals": [record],
            "approved_step": None,
            "pending": None,
            "decision": None,
            "history": [
                {
                    "kind": "approval_denied",
                    "step": pending["step"],
                    "agent": pending["agent"],
                    "instructions": pending["instructions"],
                    "content": f"Denied ({denial}).{note} Do not retry the same action.",
                }
            ],
        }

    def after_approval(state: State) -> str:
        return "execute" if state.get("decision") else "supervise"

    # --------------------------------------------------------------- execute
    async def execute(state: State) -> dict[str, Any]:
        d = state["decision"]
        step = state["steps"]
        run_id = state["run_id"]
        adapter = registry.get(d["agent"])
        spec = adapter.spec
        # Defence in depth: independent of how control reached this node.
        if policy.needs_approval(spec) and state.get("approved_step") != step:
            reason = f"{spec.name!r} reached execute without approval for step {step}"
            tracer.emit("policy_block", run_id=run_id, step=step, agent=spec.name, reason=reason)
            return _stop(RunStatus.FAILED, reason, pending=None, approved_step=None)

        request = _request(state)
        tracer.emit(
            "agent_start", run_id=run_id, step=step, agent=spec.name,
            framework=spec.framework, side_effect=spec.side_effect.value,
            idempotency_key=request.idempotency_key,
        )
        t0 = clock()
        result: AgentResult | None = None
        error: str | None = None
        try:
            raw = await asyncio.wait_for(adapter.invoke(request), timeout=spec.timeout_s)
            if isinstance(raw, AgentResult):
                result = raw
                if not raw.ok:
                    error = raw.error or "agent reported failure"
            else:
                error = f"adapter returned {type(raw).__name__}, expected AgentResult"
        except asyncio.TimeoutError:
            error = f"timed out after {spec.timeout_s}s"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        latency = clock() - t0

        tokens = (result.input_tokens + result.output_tokens) if result else 0
        cost = result.cost_usd if result else 0.0
        ok = error is None
        content = result.output if ok and result else f"Agent failed: {error}"
        if len(content) > spec.max_output_chars:
            content = content[: spec.max_output_chars] + "\n[output truncated]"
        failures = 0 if ok else state["failures"] + 1
        tracer.emit(
            "agent_end", run_id=run_id, step=step, agent=spec.name, ok=ok, error=error,
            latency_s=latency, tokens=tokens, cost_usd=cost,
        )
        update: dict[str, Any] = {
            "decision": None,
            "pending": None,
            "approved_step": None,
            "failures": failures,
            "tokens": state["tokens"] + tokens,
            "cost_usd": state["cost_usd"] + cost,
            "active_s": state["active_s"] + latency,
            "tainted": bool(state.get("tainted")) or spec.reads_untrusted,
            "history": [
                {
                    "kind": "agent_result" if ok else "agent_error",
                    "step": step,
                    "agent": spec.name,
                    "instructions": d["instructions"],
                    "content": content,
                    "untrusted": spec.reads_untrusted,
                }
            ],
        }
        if failures >= budget.max_consecutive_failures:
            update.update(
                status=RunStatus.FAILED.value,
                stop_reason=f"{failures} consecutive agent failures; last: {error}",
            )
        return update

    def after_execute(state: State) -> str:
        return "finalize" if state.get("status") else "supervise"

    # -------------------------------------------------------------- finalize
    async def finalize(state: State) -> dict[str, Any]:
        update: dict[str, Any] = {}
        status, reason = state.get("status"), state.get("stop_reason")
        if not status:
            status, reason = RunStatus.FAILED.value, "run reached finalize with no status"
            update = {"status": status, "stop_reason": reason}
        tracer.emit(
            "run_end", run_id=state["run_id"], status=status, stop_reason=reason,
            steps=state["steps"], tokens=state["tokens"], cost_usd=state["cost_usd"],
            active_s=state["active_s"], approvals=len(state.get("approvals") or []),
        )
        return update

    g = StateGraph(State)
    g.add_node("supervise", supervise)
    g.add_node("guard", guard)
    g.add_node("approval", approval)
    g.add_node("execute", execute)
    g.add_node("finalize", finalize)
    g.add_edge(START, "supervise")
    g.add_conditional_edges("supervise", after_supervise, ["supervise", "guard", "finalize"])
    g.add_conditional_edges("guard", after_guard, ["supervise", "approval", "execute"])
    g.add_conditional_edges("approval", after_approval, ["supervise", "execute"])
    g.add_conditional_edges("execute", after_execute, ["supervise", "finalize"])
    g.add_edge("finalize", END)
    return g
