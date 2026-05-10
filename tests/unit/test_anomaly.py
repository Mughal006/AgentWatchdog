"""Tests for the eight built-in anomaly rules."""

from __future__ import annotations

import time
import uuid

import pytest

from watchdog.analysis import anomaly
from watchdog.storage import db
from watchdog.storage.models import Anomaly, Session, Step, ToolCall


def _setup_session() -> Session:
    s = Session(
        id=str(uuid.uuid4()),
        name="t",
        agent_type="test",
        started_at=db.now_iso(),
    )
    db.insert_session(s)
    return s


def _mk_step(session_id: str, *, prompt_hash: str = "h",
             latency_ms: float = 100, total_tokens: int = 50,
             cost_usd: float = 0.0, model: str = "claude-3-5-sonnet-20241022",
             function_name: str = "agent.f", parent_id: str | None = None,
             response: dict | None = None, provider: str = "anthropic",
             extra: dict | None = None) -> Step:
    step = Step(
        id=str(uuid.uuid4()),
        session_id=session_id,
        parent_id=parent_id,
        timestamp=db.now_iso(),
        function_name=function_name,
        model=model,
        provider=provider,
        prompt=[{"role": "user", "content": "x"}],
        response=response or {"content": [{"type": "text", "text": "ok"}]},
        prompt_hash=prompt_hash,
        latency_ms=latency_ms,
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        extra=extra or {},
    )
    db.insert_step(step)
    db.bump_session_totals(session_id, cost_usd=cost_usd, tokens=total_tokens)
    return step


def _history_excluding(session_id: str, step_id: str) -> list[Step]:
    return [s for s in db.list_steps(session_id) if s.id != step_id]


def test_rule_loop_detected():
    s = _setup_session()
    _mk_step(s.id, prompt_hash="abc")
    _mk_step(s.id, prompt_hash="abc")
    third = _mk_step(s.id, prompt_hash="abc")
    out = anomaly.rule_loop_detected(third, _history_excluding(s.id, third.id))
    assert any(a.rule == "loop_detected" for a in out)


def test_rule_token_spike():
    s = _setup_session()
    for _ in range(4):
        _mk_step(s.id, total_tokens=100)
    spiked = _mk_step(s.id, total_tokens=2_000)
    out = anomaly.rule_token_spike(spiked, _history_excluding(s.id, spiked.id))
    assert any(a.rule == "token_spike" for a in out)


def test_rule_latency_anomaly():
    s = _setup_session()
    for _ in range(4):
        _mk_step(s.id, latency_ms=100)
    slow = _mk_step(s.id, latency_ms=2000)
    out = anomaly.rule_latency_anomaly(slow, _history_excluding(s.id, slow.id))
    assert any(a.rule == "latency_anomaly" for a in out)


def test_rule_empty_response():
    s = _setup_session()
    step = _mk_step(s.id, response={"content": [{"type": "text", "text": ""}]})
    out = anomaly.rule_empty_response(step, [])
    assert any(a.rule == "empty_response" for a in out)


def test_rule_excessive_depth():
    s = _setup_session()
    parent_id = None
    last = None
    for i in range(22):
        st = _mk_step(s.id, parent_id=parent_id)
        parent_id = st.id
        last = st
    assert last is not None
    out = anomaly.rule_excessive_depth(last, _history_excluding(s.id, last.id))
    assert any(a.rule == "excessive_depth" for a in out)


def test_rule_cost_threshold():
    """rule_cost_threshold reads sess.total_cost_usd as the 'before' total
    and adds the current step's cost to compute 'after'. The recorder
    evaluates rules *before* bumping totals, so to test the rule directly
    we leave the totals at the pre-bump state and pass the step whose
    cost will cross the threshold."""
    from watchdog.config import get_config

    cfg = get_config()
    cfg.cost_threshold_usd = 0.10

    s = _setup_session()
    # manually set total_cost_usd to a pre-bump value just under threshold
    db.get_conn().execute(
        "UPDATE sessions SET total_cost_usd = ? WHERE id = ?",
        (0.08, s.id),
    )
    triggering_step = Step(
        id=str(uuid.uuid4()),
        session_id=s.id,
        parent_id=None,
        timestamp=db.now_iso(),
        function_name="costly",
        model="claude-3-5-sonnet-20241022",
        provider="anthropic",
        prompt=[{"role": "user", "content": "x"}],
        response={"content": [{"type": "text", "text": "ok"}]},
        prompt_hash="costly",
        latency_ms=10.0,
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        cost_usd=0.05,  # 0.08 + 0.05 = 0.13 crosses the 0.10 threshold
    )
    out = anomaly.rule_cost_threshold(triggering_step, [])
    assert any(a.rule == "cost_threshold" for a in out)


def test_rule_hallucinated_tool():
    s = _setup_session()
    step = _mk_step(s.id, extra={"tool_schema_names": ["calc", "search"]})
    db.insert_tool_call(ToolCall(
        id=str(uuid.uuid4()), step_id=step.id,
        tool_name="rogue_tool", arguments={"q": "x"},
    ))
    out = anomaly.rule_hallucinated_tool(step, [])
    assert any(a.rule == "hallucinated_tool" for a in out)


def test_rule_rapid_retry():
    s = _setup_session()
    out: list = []
    # generate 5 calls within one second with same prompt hash
    for _ in range(5):
        st = _mk_step(s.id, prompt_hash="rapid", function_name="retry_fn")
        out = anomaly.rule_rapid_retry(st, _history_excluding(s.id, st.id))
    assert any(a.rule == "rapid_retry" for a in out)


def test_evaluate_step_runs_all_rules_safely():
    """Even when individual rules misbehave, evaluate_step must not raise."""
    s = _setup_session()
    step = _mk_step(s.id)

    def buggy_rule(step, history):
        raise RuntimeError("boom")

    anomaly.register_rule("buggy", buggy_rule)
    try:
        out = anomaly.evaluate_step(step)
        assert any(a.rule == "rule_error" for a in out)
    finally:
        anomaly.disable_rule("buggy")


def test_register_and_replace_custom_rule():
    s = _setup_session()
    step = _mk_step(s.id)

    def fires_always(step, history):
        return [
            Anomaly(id=str(uuid.uuid4()), session_id=step.session_id,
                    step_id=step.id, rule="always", severity="low",
                    message="hi", fired_at=db.now_iso()),
        ]

    anomaly.register_rule("custom_x", fires_always)
    try:
        out = anomaly.evaluate_step(step)
        assert any(a.rule == "always" for a in out)
    finally:
        anomaly.disable_rule("custom_x")
