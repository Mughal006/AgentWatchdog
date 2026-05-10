"""Tests for trace graph builder + cross-run diff."""

from __future__ import annotations

import uuid

from watchdog.analysis.graph import build_graph, diff_sessions
from watchdog.storage import db
from watchdog.storage.models import Session, Step


def _seed_linear(name: str) -> str:
    s = Session(id=str(uuid.uuid4()), name=name, agent_type="t",
                started_at=db.now_iso())
    db.insert_session(s)
    parent = None
    for i in range(3):
        sid = str(uuid.uuid4())
        db.insert_step(Step(
            id=sid, session_id=s.id, parent_id=parent,
            timestamp=db.now_iso(), function_name=f"step_{i}",
            model="claude-3-5-haiku-20241022" if i % 2 == 0 else None,
            provider="anthropic" if i % 2 == 0 else None,
            prompt=None, response=None,
            prompt_hash="", latency_ms=1.0,
            prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0,
        ))
        parent = sid
    return s.id


def test_build_graph_links_parent_to_child():
    sid = _seed_linear("a")
    g = build_graph(sid)
    assert len(g.nodes) == 3
    assert len(g.edges) == 2  # 3 nodes -> 2 parent links
    dot = g.to_dot()
    assert "digraph" in dot


def test_diff_sessions_marks_only_in():
    a_id = _seed_linear("a")
    b_id = _seed_linear("b")
    # Add an extra step to B that A doesn't have.
    extra_id = str(uuid.uuid4())
    db.insert_step(Step(
        id=extra_id, session_id=b_id, parent_id=None,
        timestamp=db.now_iso(), function_name="bonus_step",
        model=None, provider=None, prompt=None, response=None,
        prompt_hash="", latency_ms=0,
        prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0,
    ))
    d = diff_sessions(a_id, b_id)
    assert "fn:bonus_step" in d.only_in_b
