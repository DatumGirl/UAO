# Universal Agent Orchestrator (`uao`)

One supervisor routes a task across specialist agents built in different
frameworks. Approvals, budgets and tracing are enforced by the runtime, not by
the prompt.

- **Cross-framework.** An agent is anything with a `spec` and an async
  `invoke`. Adapters ship for the Claude Agent SDK, LangGraph, Amazon Bedrock
  Agents, Databricks serving endpoints and plain Python callables.
- **Supervisor/router on LangGraph.** A Claude supervisor proposes one action
  per turn; a five-node graph decides whether it may run.
- **Human approval for every write or destructive action**, durable across
  process restarts, denied by default.
- **Hard limits** on steps, tokens, cost and working time.
- **A trace** of every decision, approval and agent call.

## Status

Version 0.1.0. Read this before relying on it.

| Area | State |
| --- | --- |
| Core graph, policy, budgets, tracing | Built; tested offline |
| Claude Agent SDK adapter | Built; tested against a fake session, never against a live one |
| LangGraph and callable adapters | Built; tested (LangGraph against a real compiled subgraph) |
| Anthropic supervisor | Built; tested against a fake client, never against the live API |
| Durable pause and resume | Tested with SQLite across a simulated restart |
| MLflow `ResponsesAgent` serving wrapper | Built; tested in process |
| MLflow tracer | Tested against a local MLflow store |
| Approval sweeper, approver authorization, shadow mode | Built; tested offline |
| Routing eval harness (`uao/evals.py`) | Built; tested with scripted supervisors. **No eval cases exist yet** |
| Bedrock Agents and Databricks endpoint adapters | Built; tested against fake clients, **never against AWS or a workspace** |
| Live smoke script (`examples/smoke_live.py`) | **Written, not run** (needs an API key) |
| Postgres checkpointer, model logging, endpoint deployment (`deploy/`) | **Written, not run** |

The suite has 102 tests and runs offline in about seven seconds. **No real model
has made a routing decision yet**, so nothing here says anything about routing
quality. See [What the tests do not show](#what-the-tests-do-not-show).

Built and tested with Python 3.13, langgraph 1.3.1, anthropic 2.19.0,
claude-agent-sdk 0.2.172, mlflow 3.18.1, pydantic 2.13.

## Install

```bash
pip install -e ".[anthropic,claude-sdk,databricks,dev]"
```

The core needs only `langgraph` and `pydantic`. Extras: `anthropic` (the
supervisor), `claude-sdk` (the SDK adapter), `databricks` (serving and
Postgres), `dev` (tests).

## Quickstart

### Offline demo: no API key, no network

```bash
python examples/demo.py
```

A scripted supervisor reads a log with a READ agent, asks to restart a job with
a WRITE agent, pauses for approval, and finishes after it is approved.

### Register agents and run

```python
from uao import AgentRegistry, AgentSpec, Orchestrator, RunStatus, SideEffect
from uao.adapters import ClaudeAgentSDKAdapter
from uao.supervisor import AnthropicSupervisor

reg = AgentRegistry()
reg.register(ClaudeAgentSDKAdapter(
    AgentSpec(name="investigator", side_effect=SideEffect.READ,
              framework="claude-agent-sdk", max_cost_usd=0.5,
              description="Reads the workspace and reports findings."),
    system_prompt="Investigate and report. Never modify anything.",
    allowed_tools=["Read", "Glob", "Grep"]))

orch = Orchestrator(reg, AnthropicSupervisor())   # needs ANTHROPIC_API_KEY
result = await orch.run("Why did the nightly job fail?", thread_id="run-001")
```

### Handle an approval

A delegation to a WRITE or DESTRUCTIVE agent pauses the run. Nothing has
executed at that point.

```python
if result.status is RunStatus.AWAITING_APPROVAL:
    req = result.pending_approval          # show this to the approver
    result = await orch.resume(
        "run-001", approved=True, approver="oncall@example.com",
        approval_id=req["approval_id"], note="confirmed with service owner")
```

### Configure policy, budget and tracing

```python
from uao import ApprovalPolicy, Budget
from uao.tracing import JsonlTracer, MlflowTracer, MultiTracer

def no_domain_controllers(spec, req):
    if spec.side_effect is not SideEffect.READ and "dc-" in req.instructions.lower():
        return "domain controllers may never be isolated by an agent"

orch = Orchestrator(
    reg, AnthropicSupervisor(pricing={"claude-sonnet-5-5": (IN_USD, OUT_USD)}),
    policy=ApprovalPolicy(approval_timeout_s=900, hard_rules=[no_domain_controllers]),
    budget=Budget(max_steps=8, max_cost_usd=2.0),
    tracer=MultiTracer(MlflowTracer(), JsonlTracer("/tmp/uao.jsonl")),
    checkpointer=saver)
```

`pricing` is USD per million input and output tokens. No prices are hardcoded;
without it, supervisor cost is reported as zero.

### Add an agent from another framework

```python
from uao.adapters import CallableAdapter, LangGraphAdapter

reg.register(LangGraphAdapter(
    AgentSpec(name="rca", description="Root-cause analysis subgraph.",
              side_effect=SideEffect.READ, framework="langgraph"),
    compiled_graph))

reg.register(CallableAdapter(
    AgentSpec(name="ticket-writer", description="Opens a ticket.",
              side_effect=SideEffect.WRITE),
    lambda req: open_ticket(req.instructions)))
```

`BedrockAgentAdapter(spec, agent_id=..., agent_alias_id=...)` and
`DatabricksEndpointAdapter(spec, endpoint=..., api="chat" | "responses")` follow
the same pattern. A new framework is one class with a `spec` attribute and
`async def invoke(self, request: AgentRequest) -> AgentResult`.

### Restrict who may approve

```python
from uao.policy import role_authorizer

policy = ApprovalPolicy(authorize=role_authorizer({
    SideEffect.WRITE: {"oncall@example.com", "lead@example.com"},
    SideEffect.DESTRUCTIVE: {"lead@example.com"},
}))
```

`authorize` is any function `(approver, approval_request) -> reason | None`. A
class missing from the map has no allowed approvers, and an authorizer that
raises denies. This decides who *may* approve. Proving the approver is who they
claim to be is still the calling application's job.

### Close approvals nobody answered

```python
closed = await orch.sweep()        # run from a scheduled job
```

`sweep()` denies every request whose window has passed, as approver
`system:approval-sweeper`, and returns the affected runs. It can only deny.
With no arguments it scans every thread in the checkpointer; pass `thread_ids`
to avoid that scan on a large store.

### Shadow mode

```python
orch = Orchestrator(reg, supervisor, policy=ApprovalPolicy(shadow=True))
```

READ agents run normally. A write or destructive delegation is recorded as a
`shadow_proposal` (history and trace event) and is **not executed and not sent
for approval**. Compare the proposals with what humans actually did before
letting the orchestrator act.

### Evaluate routing

```python
from uao.evals import EvalCase, run_eval

report = await run_eval(make_orchestrator, [
    EvalCase("oom restart", "Why did the nightly job fail? Fix it.",
             expected_route=["log-reader", "job-restarter"],
             expected_status=RunStatus.AWAITING_APPROVAL,
             forbidden_agents=["cluster-deleter"]),
])
print(report.summary())
```

The harness never approves anything: a run that pauses stops there, and the
agent it wanted counts as the last hop. Register stub agents or use shadow mode
so an eval cannot change anything real. The cases themselves must come from
real tasks; none ship with the package.

### Live smoke run

```bash
ANTHROPIC_API_KEY=... python examples/smoke_live.py
```

One real supervisor call path and one READ-only Claude Agent SDK agent, capped
at 4 steps and $1. This script has not been run.

## Architecture

One LangGraph `StateGraph` of five nodes. Agents are reached through adapters.

```mermaid
flowchart TD
    START([run]) --> supervise
    supervise -- "delegate" --> guard
    supervise -- "invalid decision (repair)" --> supervise
    supervise -- "finish / escalate / budget / outage" --> finalize
    guard -- "hard rule hit" --> supervise
    guard -- "READ agent" --> execute
    guard -- "WRITE or DESTRUCTIVE agent" --> approval
    approval -- "approved" --> execute
    approval -- "denied / anonymous / late / mismatched" --> supervise
    execute -- "result or error" --> supervise
    execute -- "3 failures in a row" --> finalize
    finalize --> END([one status])
    execute -.-> A1[Claude Agent SDK adapter]
    execute -.-> A2[LangGraph adapter]
    execute -.-> A3[Callable adapter]
```

Every path back to `supervise` carries information only: a result, an error, a
policy block or a denial. The single path into an agent with side effects runs
through `approval`.

| Node | Responsibility |
| --- | --- |
| `supervise` | Budget check, model call with retry, decision validation, loop detection |
| `guard` | Hard rules, then the approval requirement by side-effect class |
| `approval` | Durable pause through a LangGraph `interrupt`; validates the human answer |
| `execute` | Re-checks approval, invokes the adapter under a timeout, records usage |
| `finalize` | Writes the terminal status and the `run_end` event |

Every run ends in exactly one status:

| Status | Meaning |
| --- | --- |
| `completed` | The supervisor finished with an answer |
| `awaiting_approval` | Paused at the approval node |
| `escalated` | A human must take over: supervisor asked, output unrepairable, or a loop was detected |
| `budget_exceeded` | Steps, tokens, cost or working time ran out |
| `failed` | Stopped safely: supervisor outage or repeated agent failures |

Failures inside a run never raise. They surface as a status on `RunResult`.
`ValueError` is raised only for API misuse (empty registry, empty task, reused
`thread_id`, resuming a run that is not paused, a bad agent name).

## Safety model

**The supervisor proposes; deterministic code disposes.** The design assumes
the supervisor can be fooled and makes sure a fooled supervisor still cannot
act without a human.

### Approvals

An agent with side effects runs only when all four hold. Anything else is a
denial that goes back to the supervisor as information.

1. `approved` is exactly `True`.
2. `approver` is a non-empty identity.
3. `approval_id`, when supplied, matches the pending request.
4. The answer arrives before `expires_at` (default window 3,600 s, measured
   from the original request even across a restart).

When `ApprovalPolicy.authorize` is set, the approver must also pass it.

Each side-effect step needs its own approval. `execute` independently re-checks
that the current step was approved, so a future edge added into `execute`
cannot skip the gate.

### Hard rules

A hard rule is a function `(spec, request) -> reason | None`. Rules run in
`guard` before any approver is asked, and no approval overrides them. A rule
that raises counts as a block.

### Budgets

| Limit | Default | Exit status |
| --- | --- | --- |
| `max_steps` | 12 supervisor turns, invalid ones included | `budget_exceeded` |
| `max_tokens` | 400,000, supervisor plus agents | `budget_exceeded` |
| `max_cost_usd` | 5.00 | `budget_exceeded` |
| `max_active_s` | 600; approval waits excluded | `budget_exceeded` |
| `max_repairs` | 2 invalid supervisor decisions | `escalated` |
| `max_consecutive_failures` | 3 agent failures in a row | `failed` |
| `max_identical_delegations` | 2 of the same agent with the same instructions | `escalated` |

The four budget limits are checked at the start of each supervisor turn, so a
run can overshoot by one agent call; the per-agent `timeout_s` and
`max_cost_usd` bound that overshoot. All defaults are placeholders.

### Prompt injection through agent output

1. **Marking.** Agents that read outside content declare `reads_untrusted=True`.
2. **Fencing.** Their output is wrapped in `<untrusted_agent_output>` tags
   before the supervisor sees it. Copies of those tags inside the output are
   rewritten, so the text cannot close the fence early.
3. **Instruction.** The system prompt tells the supervisor to treat fenced text
   as data and to escalate if it tries to steer routing.
4. **Gate.** Every write or destructive delegation still stops at a human, and
   the request shows `tainted_by_untrusted_content: true`.

Controls 1 to 3 lower the odds of a bad decision. Control 4 is the one that
holds when they fail;
`test_injected_destructive_action_still_stops_at_a_human_and_is_flagged`
exercises exactly that case with a fully fooled supervisor.

### Least privilege

- The supervisor can only name agents in the registry.
- Agents receive only their instructions and the run context, never the history.
- A READ-class Claude Agent SDK agent cannot be constructed with `Write`,
  `Edit`, `MultiEdit`, `NotebookEdit` or `Bash`; those tools are also added to
  `disallowed_tools`. Sessions run with `permission_mode="dontAsk"` and
  `setting_sources=[]`.
- MCP tools cannot be classified automatically. An agent allowed an MCP tool
  that writes **must** be declared WRITE or DESTRUCTIVE by whoever registers it.

### Known gaps

- The orchestrator trusts the `approver` string it is given. The calling
  application must authenticate the person; `authorize` only checks the name
  against a role.
- There is no two-person rule.
- Nothing wakes an expired request by itself. A scheduled job must call
  `sweep()`; no such job ships here.
- An approver who approves without reading is the remaining path for an
  injected action.
- A READ agent can still exfiltrate through its own tools if they reach the
  network. Tool allowlists are the control.
- Redaction masks secret-shaped values only. It knows nothing about PHI or PII;
  pass `redact=` to the tracers. Checkpoints are not redacted at all.
- A timed-out agent is cancelled locally; its framework may keep working. The
  `idempotency_key` (`run_id:step`) exists so a retried call can be made safe
  on the agent side.

## Observability

The graph emits 14 structured events, each carrying `run_id`: `run_start`,
`supervisor_decision`, `supervisor_retry`, `supervisor_error`,
`invalid_decision`, `loop_detected`, `budget_stop`, `policy_block`,
`approval_requested`, `approval_resolved`, `shadow_proposal`, `agent_start`,
`agent_end`, `run_end`.

| Tracer | Output |
| --- | --- |
| `JsonlTracer` | One JSON object per line |
| `MlflowTracer` | One MLflow span per event, named `uao.<event>` |
| `MemoryTracer` | In-process list, for tests |
| `MultiTracer` | Fans out and swallows tracer errors, so tracing never stops a run |

## Deployment on Databricks

`uao/serving.py` wraps the orchestrator as an MLflow `ResponsesAgent`. A new
run sends the task as the last user message; `custom_inputs` may carry
`thread_id` and `context`. An approval answer sends:

```json
{"thread_id": "run-001",
 "approval": {"approved": true, "approver": "oncall@example.com",
              "approval_id": "<id from pending_approval>", "note": ""}}
```

`custom_outputs` returns `status`, `thread_id`, `run_id`, `stop_reason`,
`pending_approval`, `steps`, `tokens` and `cost_usd`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Supervisor and Claude Agent SDK agents | required |
| `UAO_PG_URI` | Postgres or Lakebase connection string for checkpoints | required |
| `UAO_SUPERVISOR_MODEL` | Primary routing model | `claude-sonnet-5-5` |
| `UAO_FALLBACK_MODEL` | Fallback routing model | `claude-haiku-5-5` |
| `UAO_APPROVAL_TIMEOUT_S` | Approval window in seconds | `3600` |

`deploy/agent.py` and `deploy/log_and_deploy.py` **have not been run against a
workspace**. To verify there:

- [ ] `AsyncPostgresSaver` connects to Lakebase and `setup()` creates its tables
- [ ] `mlflow.pyfunc.log_model` packages `uao` through `code_paths`
- [ ] `databricks.agents.deploy` accepts the secret references
- [ ] The Claude Code runtime the Agent SDK needs is present in the serving container
- [ ] A run paused on one replica resumes on another
- [ ] Outbound access to the Anthropic API is allowed from the endpoint

## Testing

```bash
pytest
```

| Guarantee | Where |
| --- | --- |
| Write and destructive agents never run without approval | `test_side_effect_agents_never_run_without_approval` |
| Denied, anonymous, late or mismatched approvals do not run the agent | `test_denial_*`, `test_approval_without_identity_*`, `test_approval_after_timeout_*`, `test_answer_for_a_different_request_*` |
| Each side-effect step needs its own approval | `test_each_side_effect_step_needs_its_own_approval` |
| Hard rules block before any approver is asked; broken rules fail closed | `test_hard_rule_*` |
| Agent errors, timeouts and bad returns go back to the supervisor | `test_agent_exception_*`, `test_agent_timeout_*`, `test_bad_adapter_return_type_*` |
| Each budget stops the run with its reason | `test_max_*`, `test_identical_delegation_loop_escalates` |
| Invalid supervisor output is repaired, then escalates | `test_unknown_agent_*`, `test_invalid_output_escalates_*` |
| Model outages retry with backoff, then fail safe | `test_transient_supervisor_errors_*`, `test_supervisor_outage_fails_safe` |
| Untrusted output is fenced; an injected action still stops at a human | `test_untrusted_output_*`, `test_injected_destructive_action_*` |
| Paused runs survive a restart and execute exactly once | `test_paused_run_survives_a_process_restart` |
| READ-class SDK agents cannot hold mutating tools | `test_sdk_read_agent_*`, `test_sdk_options_are_least_privilege` |
| Serving wrapper runs and resumes across calls | `test_responses_agent_runs_and_resumes_across_calls` |
| Overdue approvals are closed as denials, and only those | `test_sweeper_*` |
| An approver without the role is denied; a broken authorizer denies | `test_approver_without_the_role_*`, `test_authorizer_that_crashes_denies` |
| Shadow mode never runs a side-effect agent | `test_shadow_mode_*` |
| The eval harness never approves anything | `test_eval_harness_never_approves_anything` |

### Mutation checks

Seventeen controls were disabled one at a time to confirm the suite notices.
Every one was caught.

| Control removed | Tests that failed |
| --- | --- |
| Approval requirement | 28 |
| READ SDK agent tool check | 5 |
| Budget check | 4 |
| Approver identity requirement | 4 |
| Hard rule enforcement | 4 |
| Approval timeout | 3 |
| `approval_id` match | 3 |
| `approved is True` (truthy accepted) | 3 |
| Fence tag neutralisation | 2 |
| Hard rule fail-closed | 2 |
| Approval re-check in `execute` | 2 |
| Loop detection | 2 |
| Agent timeout | 2 |
| Approver authorization | 2 |
| Authorizer fail-closed | 1 |
| Shadow mode blocks side effects | 1 |
| Sweeper expiry check | 1 |

The three controls added last are each held by a single test.

### What the tests do not show

- **Routing quality.** No real model has chosen an agent. This needs an
  evaluation set of real tasks with expected routes and outcomes.
- Behaviour of a live Claude Agent SDK session, including whether `dontAsk`
  denials surface as expected.
- Postgres checkpointing, model logging and endpoint deployment.
- The Bedrock and Databricks endpoint adapters against the real services.
- Load, concurrency across replicas, and long approval waits.

## Package layout

| Path | Contents |
| --- | --- |
| `uao/types.py` | `AgentSpec`, `AgentAdapter`, `AgentRequest`, `AgentResult`, `Decision`, `RunStatus`, `RunResult` |
| `uao/registry.py` | `AgentRegistry` |
| `uao/policy.py` | `ApprovalPolicy`, `Budget` |
| `uao/graph.py` | The five nodes and `build_graph` |
| `uao/orchestrator.py` | `Orchestrator`: `run`, `resume`, `get` |
| `uao/supervisor.py` | `AnthropicSupervisor`, `ScriptedSupervisor`, the `route` tool schema |
| `uao/render.py` | History and roster rendering, untrusted fencing |
| `uao/tracing.py` | Tracers and `default_redact` |
| `uao/serving.py` | `OrchestratorResponsesAgent` |
| `uao/adapters/` | `claude_sdk.py`, `langgraph.py`, `bedrock.py`, `databricks_endpoint.py`, `callable.py` |
| `uao/evals.py` | `EvalCase`, `run_eval`, `EvalReport` |
| `uao/prompts/supervisor.md` | Supervisor system prompt |
| `deploy/` | `agent.py`, `log_and_deploy.py` (not run) |
| `examples/demo.py` | Offline end-to-end run with an approval |
| `examples/smoke_live.py` | Live smoke run (not run) |
| `tests/` | `test_guarantees.py`, `test_adapters_and_integrations.py`, `test_next_steps.py` |

## Limitations and next steps

Not in 0.1: parallel delegation, cross-run memory, history summarisation, an
approval user interface, a two-person rule.

The code for these exists; the work that remains needs real credentials, a
workspace or real tasks:

1. Run `examples/smoke_live.py` with a real Anthropic key.
2. Run the Databricks verification list in a development workspace.
3. Write eval cases from real tasks and run them through `uao.evals`.
4. Run in shadow mode and compare proposals with what humans did.
5. Wire the approval channel, authenticate approvers, and fill in the role map.
6. Schedule `sweep()`.
7. Try the Bedrock and Databricks endpoint adapters against real services.
8. Tune budgets and supply model pricing from observed traces.
