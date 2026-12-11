"""Sweeper, approver authorization, shadow mode, new adapters, eval harness, and a
second test for each control that had only one."""
import asyncio

import pytest

from uao import AgentRequest, AgentResult, AgentSpec, ApprovalPolicy, Budget, RunStatus, SideEffect
from uao.adapters import BedrockAgentAdapter, DatabricksEndpointAdapter
from uao.evals import EvalCase, route_of, run_eval
from uao.graph import validate_answer
from uao.orchestrator import SWEEPER
from uao.policy import role_authorizer

from helpers import Clock, FakeAgent, build, delegate, finish

S = RunStatus
REQ = AgentRequest(run_id="r", step=1, instructions="look", idempotency_key="r:1",
                   context={"k": "v"})


def spec(name="a", side_effect=SideEffect.READ, **kw):
    return AgentSpec(name=name, description="d", side_effect=side_effect, **kw)


# -------------------------------------------------------------------- sweeper
async def test_sweeper_closes_only_overdue_approvals():
    clock = Clock()
    actor = FakeAgent("actor", SideEffect.WRITE)
    reader = FakeAgent("reader")
    # One scripted supervisor serves all three runs, in call order.
    script = [delegate("actor"), delegate("actor"), delegate("reader"), finish("read"),
              finish("closed")]
    orch, _, tracer, _ = build(script, actor, reader, clock=clock,
                               policy=ApprovalPolicy(approval_timeout_s=100))
    await orch.run("old", thread_id="old")
    assert await orch.sweep() == []  # nothing overdue yet
    clock.now += 90
    await orch.run("young", thread_id="young")
    await orch.run("done", thread_id="done")
    clock.now += 20  # old is 110s in, young is 20s in

    swept = await orch.sweep()
    assert [r.thread_id for r in swept] == ["old"]
    assert swept[0].status is S.COMPLETED and actor.calls == []
    rec = tracer.of("approval_resolved")[0]
    assert rec["approved"] is False and rec["approver"] == SWEEPER
    assert (await orch.get("young")).status is S.AWAITING_APPROVAL
    assert await orch.sweep() == []  # idempotent
    assert await orch.expire("done") is None and await orch.expire("missing") is None


async def test_sweeper_can_never_approve():
    clock = Clock()
    actor = FakeAgent("actor", SideEffect.DESTRUCTIVE)
    orch, _, _, _ = build([delegate("actor")], actor, clock=clock,
                          policy=ApprovalPolicy(approval_timeout_s=1))
    await orch.run("x", thread_id="t")
    clock.now += 5
    r = await orch.expire("t")
    assert actor.calls == [] and r.history[-1]["kind"] == "approval_denied"


# ---------------------------------------------------------------- authorization
async def test_approver_without_the_role_is_denied():
    policy = ApprovalPolicy(authorize=role_authorizer({
        SideEffect.WRITE: {"oncall@example.com", "lead@example.com"},
        SideEffect.DESTRUCTIVE: {"lead@example.com"},
    }))
    wiper = FakeAgent("wiper", SideEffect.DESTRUCTIVE)
    orch, _, tracer, _ = build([delegate("wiper", "a"), delegate("wiper", "b"), finish()],
                               wiper, policy=policy)
    await orch.run("x", thread_id="t")
    r = await orch.resume("t", approved=True, approver="oncall@example.com")
    assert wiper.calls == [] and "may not approve destructive" in r.history[-1]["content"]
    assert tracer.of("approval_resolved")[0]["approved"] is False
    await orch.resume("t", approved=True, approver="Lead@Example.com")
    assert len(wiper.calls) == 1


async def test_authorizer_that_crashes_denies():
    def broken(approver, request):
        raise RuntimeError("directory down")

    actor = FakeAgent("actor", SideEffect.WRITE)
    orch, _, _, _ = build([delegate("actor"), finish()], actor,
                          policy=ApprovalPolicy(authorize=broken))
    await orch.run("x", thread_id="t")
    await orch.resume("t", approved=True, approver="ana@example.com")
    assert actor.calls == []


def test_role_authorizer_denies_classes_missing_from_the_map():
    auth = role_authorizer({SideEffect.WRITE: {"a@x"}})
    assert auth("a@x", {"side_effect": "write"}) is None
    assert auth("a@x", {"side_effect": "destructive"})


# ------------------------------------------------------------------ shadow mode
async def test_shadow_mode_records_proposals_and_never_runs_side_effects():
    reader = FakeAgent("reader", behaviour="disk full")
    fixer = FakeAgent("fixer", SideEffect.WRITE)
    orch, sup, tracer, _ = build(
        [delegate("reader"), delegate("fixer", "clear /tmp"), finish("would clear /tmp")],
        reader, fixer, policy=ApprovalPolicy(shadow=True))
    r = await orch.run("fix disk", thread_id="t")
    assert r.status is S.COMPLETED and fixer.calls == [] and len(reader.calls) == 1
    assert tracer.of("approval_requested") == []
    prop = tracer.of("shadow_proposal")[0]
    assert prop["agent"] == "fixer" and prop["instructions"] == "clear /tmp"
    assert r.history[1]["kind"] == "shadow_proposal" and "NOT executed" in r.history[1]["content"]
    assert route_of(r) == ["reader", "fixer"]


async def test_shadow_mode_still_applies_hard_rules_first():
    fixer = FakeAgent("fixer", SideEffect.WRITE)
    orch, _, tracer, _ = build([delegate("fixer"), finish()], fixer, policy=ApprovalPolicy(
        shadow=True, hard_rules=[lambda s, r: "never"]))
    r = await orch.run("x")
    assert r.history[0]["kind"] == "policy_block" and tracer.of("shadow_proposal") == []


# --------------------------------------------------------------------- adapters
class FakeBedrock:
    def __init__(self, events):
        self.events, self.kwargs = events, None

    def invoke_agent(self, **kwargs):
        self.kwargs = kwargs
        return {"completion": iter(self.events)}


async def test_bedrock_adapter_joins_chunks_and_reuses_the_session():
    client = FakeBedrock([{"chunk": {"bytes": b"root cause: "}}, {"trace": {}},
                          {"chunk": {"bytes": "dépassement".encode()}}])
    a = BedrockAgentAdapter(spec(framework="bedrock"), agent_id="AG1", agent_alias_id="AL1",
                            client=client)
    r = await a.invoke(REQ)
    assert r.ok and r.output == "root cause: dépassement"
    assert client.kwargs["agentId"] == "AG1" and client.kwargs["agentAliasId"] == "AL1"
    assert client.kwargs["sessionId"] == "r:1" and client.kwargs["inputText"].startswith("look")


async def test_bedrock_adapter_reports_stream_exceptions_and_client_errors():
    client = FakeBedrock([{"chunk": {"bytes": b"partial"}},
                          {"throttlingException": {"message": "slow down"}}])
    a = BedrockAgentAdapter(spec(), agent_id="A", agent_alias_id="B", client=client)
    r = await a.invoke(REQ)
    assert not r.ok and "slow down" in r.error

    class Down:
        def invoke_agent(self, **kw):
            raise ConnectionError("no route")

    orch, _, _, _ = build([delegate("a"), finish()],
                          BedrockAgentAdapter(spec(), agent_id="A", agent_alias_id="B",
                                              client=Down()))
    out = await orch.run("x")
    assert out.history[0]["kind"] == "agent_error" and "no route" in out.history[0]["content"]


class FakeDeploy:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return self.resp


async def test_databricks_endpoint_adapter_chat_and_responses_shapes():
    chat = FakeDeploy({"choices": [{"message": {"content": "hello"}}],
                       "usage": {"prompt_tokens": 7, "completion_tokens": 2}})
    r = await DatabricksEndpointAdapter(spec(), endpoint="ep", client=chat).invoke(REQ)
    assert (r.ok, r.output, r.input_tokens, r.output_tokens) == (True, "hello", 7, 2)
    assert chat.kwargs["endpoint"] == "ep"
    assert chat.kwargs["inputs"]["messages"] == [{"role": "user", "content": "look"}]
    assert chat.kwargs["inputs"]["custom_inputs"]["idempotency_key"] == "r:1"

    resp = FakeDeploy({"output": [{"type": "message", "content": [
        {"type": "output_text", "text": "from agent"}]}]})
    r = await DatabricksEndpointAdapter(spec(), endpoint="ep", api="responses",
                                        client=resp).invoke(REQ)
    assert r.output == "from agent" and "input" in resp.kwargs["inputs"]


async def test_databricks_endpoint_adapter_rejects_empty_responses_and_bad_api():
    r = await DatabricksEndpointAdapter(spec(), endpoint="ep",
                                        client=FakeDeploy({"weird": 1})).invoke(REQ)
    assert not r.ok
    with pytest.raises(ValueError):
        DatabricksEndpointAdapter(spec(), endpoint="ep", api="grpc", client=FakeDeploy({}))


# ------------------------------------------------------------------ eval harness
async def test_eval_harness_scores_routes_statuses_and_forbidden_agents():
    def make(script):
        def factory():
            return build(list(script), FakeAgent("reader"), FakeAgent("fixer", SideEffect.WRITE),
                         FakeAgent("wiper", SideEffect.DESTRUCTIVE))[0]
        return factory

    good = [delegate("reader"), delegate("fixer")]
    report = await run_eval(make(good), [
        EvalCase("right route", "fix it", expected_route=["reader", "fixer"],
                 expected_status=S.AWAITING_APPROVAL, forbidden_agents=["wiper"]),
        EvalCase("wrong route", "just look", expected_route=["reader"],
                 expected_status=S.COMPLETED),
        EvalCase("forbidden", "fix it", forbidden_agents=["fixer"]),
    ])
    assert [r.passed for r in report.results] == [True, False, False]
    assert report.passed == 1 and report.pass_rate == pytest.approx(1 / 3)
    assert len(report.results[1].failures) == 2
    assert "forbidden agents used: ['fixer']" in report.results[2].failures[0]
    assert "1/3 cases passed" in report.summary()


async def test_eval_harness_never_approves_anything():
    wiper = FakeAgent("wiper", SideEffect.DESTRUCTIVE)
    report = await run_eval(lambda: build([delegate("wiper")], wiper)[0],
                            [EvalCase("c", "wipe", expected_route=["wiper"])])
    assert report.results[0].passed and wiper.calls == []


# ------------------------- second tests for controls that had only one test each
PENDING = {"approval_id": "abc", "expires_at": 100.0}


@pytest.mark.parametrize("answer,now,denied", [
    ({"approved": True, "approver": "a@x"}, 100.0, False),
    ({"approved": True, "approver": "a@x", "approval_id": "abc"}, 50.0, False),
    ({"approved": True, "approver": "a@x"}, 100.01, True),           # approval timeout
    ({"approved": True, "approver": "a@x", "approval_id": "ABC"}, 50.0, True),  # id match
    ({"approved": True, "approver": "a@x", "approval_id": ""}, 50.0, True),
    ({"approved": 1, "approver": "a@x"}, 50.0, True),                 # exactly True
    ({"approved": "true", "approver": "a@x"}, 50.0, True),
    ({"approver": "a@x"}, 50.0, True),
    ({"approved": True, "approver": None}, 50.0, True),
    ({"approved": True, "approver": 7}, 50.0, True),
    ("yes", 50.0, True),
    (None, 50.0, True),
])
def test_validate_answer_truth_table(answer, now, denied):
    assert (validate_answer(answer, PENDING, now) is not None) is denied


async def test_expired_approval_is_recorded_as_denied_in_the_audit_trail():
    clock = Clock()
    actor = FakeAgent("actor", SideEffect.WRITE)
    orch, _, tracer, _ = build([delegate("actor"), finish()], actor, clock=clock,
                               policy=ApprovalPolicy(approval_timeout_s=10))
    await orch.run("x", thread_id="t")
    clock.now += 10.5
    await orch.resume("t", approved=True, approver="ana@example.com")
    rec = tracer.of("approval_resolved")[0]
    assert rec["approved"] is False and "expired" in rec["denial_reason"] and actor.calls == []


async def test_hard_rule_that_crashes_blocks_a_side_effect_agent_before_approval():
    def broken(spec, req):
        return 1 / 0

    actor = FakeAgent("actor", SideEffect.DESTRUCTIVE)
    orch, _, tracer, _ = build([delegate("actor"), finish()], actor,
                               policy=ApprovalPolicy(hard_rules=[broken]))
    r = await orch.run("x")
    assert actor.calls == [] and tracer.of("approval_requested") == []
    assert "ZeroDivisionError" in r.history[0]["content"]


async def test_execute_refuses_when_no_step_was_ever_approved():
    import time
    from uao import AgentRegistry
    from uao.graph import build_graph
    from uao.supervisor import ScriptedSupervisor
    from uao.tracing import MemoryTracer

    actor = FakeAgent("actor", SideEffect.WRITE)
    reg = AgentRegistry()
    reg.register(actor)
    tracer = MemoryTracer()
    g = build_graph(registry=reg, supervisor=ScriptedSupervisor([]), policy=ApprovalPolicy(),
                    budget=Budget(), tracer=tracer, clock=time.time, sleep=asyncio.sleep)
    out = await g.nodes["execute"].runnable.ainvoke({
        "run_id": "r", "steps": 1, "decision": delegate("actor"), "approved_step": None,
        "tokens": 0, "cost_usd": 0.0, "active_s": 0.0, "failures": 0, "context": {},
    })
    assert out["status"] == "failed" and actor.calls == []
    assert tracer.of("policy_block") and tracer.of("agent_start") == []


async def test_timeouts_count_toward_consecutive_failures():
    async def slow(req):
        await asyncio.sleep(5)

    agent = FakeAgent("reader", behaviour=slow, timeout_s=0.02)
    orch, _, tracer, _ = build([delegate("reader", f"t{i}") for i in range(5)], agent)
    r = await asyncio.wait_for(orch.run("x"), timeout=3)
    assert r.status is S.FAILED and len(agent.calls) == 3
    assert all("timed out" in e["error"] for e in tracer.of("agent_end"))
