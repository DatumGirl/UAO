"""Core data types. Nothing in this module depends on any agent framework."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SideEffect(str, Enum):
    """What an agent can do to the world. Drives the approval gate."""

    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    AWAITING_APPROVAL = "awaiting_approval"
    ESCALATED = "escalated"
    BUDGET_EXCEEDED = "budget_exceeded"
    FAILED = "failed"


class AgentSpec(BaseModel):
    """Declared facts about an agent. Safety-relevant fields are enforced by the graph."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    side_effect: SideEffect
    reads_untrusted: bool = False
    timeout_s: float = Field(default=120, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_output_chars: int = Field(default=8000, gt=0)
    framework: str = "custom"


class AgentRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    step: int
    instructions: str
    context: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str


class AgentResult(BaseModel):
    ok: bool
    output: str = ""
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class AgentAdapter(Protocol):
    spec: AgentSpec

    async def invoke(self, request: AgentRequest) -> AgentResult: ...


class Decision(BaseModel):
    """The one thing a supervisor may return per turn."""

    model_config = ConfigDict(extra="ignore")

    action: Literal["delegate", "finish", "escalate"]
    reason: str = Field(min_length=1)
    agent: str | None = None
    instructions: str | None = None
    final_answer: str | None = None

    @model_validator(mode="after")
    def _required_fields(self) -> "Decision":
        if self.action == "delegate":
            if not (self.agent and self.agent.strip()):
                raise ValueError("delegate requires 'agent'")
            if not (self.instructions and self.instructions.strip()):
                raise ValueError("delegate requires 'instructions'")
        if self.action == "finish" and not (self.final_answer and self.final_answer.strip()):
            raise ValueError("finish requires 'final_answer'")
        return self


class SupervisorTurn(BaseModel):
    """Raw supervisor output plus usage. The graph validates `decision`."""

    decision: Any = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""


@runtime_checkable
class Supervisor(Protocol):
    async def decide(
        self, task: str, history: list[dict[str, Any]], agents: list[AgentSpec]
    ) -> SupervisorTurn: ...


class RunResult(BaseModel):
    run_id: str
    thread_id: str
    status: RunStatus
    answer: str | None = None
    stop_reason: str | None = None
    pending_approval: dict[str, Any] | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
