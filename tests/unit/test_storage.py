"""Tests for the SQLite storage engine."""

from __future__ import annotations

import json
import uuid

from watchdog.storage import db
from watchdog.storage.models import Anomaly, Session, Snapshot, Step, ToolCall


def _new_session(name: str = "t") -> Session:
    return Session(
        id=str(uuid.uuid4()),
        name=name,
        agent_type="test",
        started_at=db.now_iso(),
    )


def test_insert_and_list_session():
    s = _new_session()
    db.insert_session(s)
    listed = db.list_sessions()
    assert len(listed) == 1
    assert listed[0].id == s.id


def test_step_insertion_and_retrieval():
    s = _new_session()
    db.insert_session(s)
    step = Step(
        id=str(uuid.uuid4()),
        session_id=s.id,
        parent_id=None,
        timestamp=db.now_iso(),
        function_name="agent",
        model="claude-3-5-sonnet-20241022",
        provider="anthropic",
        prompt=[{"role": "user", "content": "hi"}],
        response={"content": [{"type": "text", "text": "ok"}]},
        prompt_hash="abc",
        latency_ms=12.0,
        prompt_tokens=10,
        completion_tokens=4,
        total_tokens=14,
        cost_usd=0.0001,
    )
    db.insert_step(step)
    fetched = db.list_steps(s.id)
    assert len(fetched) == 1
    assert fetched[0].model == "claude-3-5-sonnet-20241022"
    assert fetched[0].prompt[0]["content"] == "hi"


def test_session_totals_bump_correctly():
    s = _new_session()
    db.insert_session(s)
    db.bump_session_totals(s.id, cost_usd=0.5, tokens=100)
    db.bump_session_totals(s.id, cost_usd=0.3, tokens=50, anomalies_added=2)
    fetched = db.get_session(s.id)
    assert fetched is not None
    assert abs(fetched.total_cost_usd - 0.8) < 1e-9
    assert fetched.total_tokens == 150
    assert fetched.step_count == 2
    assert fetched.anomaly_count == 2


def test_snapshot_roundtrip():
    s = _new_session()
    db.insert_session(s)
    step = Step(
        id=str(uuid.uuid4()),
        session_id=s.id,
        parent_id=None,
        timestamp=db.now_iso(),
        function_name="x",
        model=None,
        provider=None,
        prompt=None,
        response=None,
        prompt_hash="",
        latency_ms=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        cost_usd=0,
    )
    db.insert_step(step)
    snap = Snapshot(id=str(uuid.uuid4()), step_id=step.id,
                    state_json=json.dumps({"k": "v"}))
    db.insert_snapshot(snap)
    fetched = db.get_snapshot(step.id)
    assert fetched is not None
    assert fetched.state == {"k": "v"}


def test_purge_older_than_keeps_recent():
    s_old = _new_session("old")
    s_old.started_at = "2000-01-01T00:00:00.000+00:00"
    db.insert_session(s_old)
    s_new = _new_session("new")
    db.insert_session(s_new)

    n = db.purge_older_than(30)
    assert n == 1
    remaining = db.list_sessions()
    assert {x.name for x in remaining} == {"new"}


def test_step_depth_walks_to_root():
    s = _new_session()
    db.insert_session(s)
    parent_id = None
    last_id = None
    for i in range(5):
        sid = str(uuid.uuid4())
        db.insert_step(Step(
            id=sid, session_id=s.id, parent_id=parent_id,
            timestamp=db.now_iso(), function_name=f"f{i}",
            model=None, provider=None, prompt=None, response=None,
            prompt_hash="", latency_ms=0,
            prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0,
        ))
        parent_id = sid
        last_id = sid
    assert db.step_depth(last_id) == 4
