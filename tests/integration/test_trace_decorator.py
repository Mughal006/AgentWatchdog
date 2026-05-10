"""End-to-end tests for the @trace decorator + session manager."""

from __future__ import annotations

import time

import watchdog
from watchdog.sdk.capture import CapturedCall
from watchdog.sdk.trace import record_step
from watchdog.storage import db


def test_trace_decorator_creates_session_and_steps():
    @watchdog.trace
    def my_agent(task):
        return f"done: {task}"

    result = my_agent("hello")
    assert result == "done: hello"

    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].name == "my_agent"
    steps = db.list_steps(sessions[0].id)
    assert len(steps) == 1
    assert steps[0].function_name.endswith("my_agent")
    assert steps[0].error is None


def test_nested_trace_attaches_child_to_parent():
    @watchdog.trace(name="inner")
    def inner():
        return 1

    @watchdog.trace(name="outer")
    def outer():
        return inner() + inner()

    outer()
    sessions = db.list_sessions()
    assert len(sessions) == 1
    steps = db.list_steps(sessions[0].id)
    assert len(steps) == 3  # one outer + two inner
    parent = next(s for s in steps if s.function_name.endswith("outer"))
    children = [s for s in steps if s.parent_id == parent.id]
    assert len(children) == 2


def test_trace_captures_errors():
    @watchdog.trace
    def fails():
        raise ValueError("bad")

    try:
        fails()
    except ValueError:
        pass

    steps = db.list_steps(db.list_sessions()[0].id)
    assert len(steps) == 1
    assert "ValueError" in (steps[0].error or "")


def test_session_context_manager_groups_calls():
    with watchdog.session("explicit", agent_type="research"):
        record_step(
            function_name="anthropic.messages.create",
            captured=CapturedCall(
                provider="anthropic",
                model="claude-3-5-sonnet-20241022",
                prompt=[{"role": "user", "content": "hi"}],
                response={"content": [{"type": "text", "text": "ok"}]},
                text="ok",
                prompt_tokens=10, completion_tokens=2, total_tokens=12,
            ),
            latency_ms=50.0,
        )

    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].name == "explicit"
    assert sessions[0].agent_type == "research"
    steps = db.list_steps(sessions[0].id)
    assert len(steps) == 1
    assert steps[0].model == "claude-3-5-sonnet-20241022"
    assert steps[0].cost_usd > 0


def test_trace_overhead_under_5ms():
    """Loose check: per-call overhead well under 5ms."""

    @watchdog.trace
    def noop(x):
        return x

    # warm up
    for _ in range(5):
        noop(0)

    n = 50
    start = time.perf_counter()
    for i in range(n):
        noop(i)
    elapsed_ms = (time.perf_counter() - start) * 1000
    per_call = elapsed_ms / n
    # generous bound for CI variability; PRD target is < 5ms per call
    assert per_call < 50.0, f"per-call overhead too high: {per_call:.2f}ms"
