"""Tests for the replay engine."""

from __future__ import annotations

import json
import uuid

from watchdog.analysis.replay import Replay, diff_state, fork_session
from watchdog.storage import db
from watchdog.storage.models import Session, Snapshot, Step


def _seed_session_with_snapshots() -> str:
    s = Session(id=str(uuid.uuid4()), name="t", agent_type="t",
                started_at=db.now_iso())
    db.insert_session(s)

    states = [
        {"counter": 0, "phase": "init"},
        {"counter": 1, "phase": "init"},
        {"counter": 1, "phase": "search"},
        {"counter": 1, "phase": "search", "result": "ok"},
    ]
    for i, st in enumerate(states):
        step = Step(
            id=str(uuid.uuid4()), session_id=s.id, parent_id=None,
            timestamp=db.now_iso(), function_name=f"step_{i}",
            model=None, provider=None, prompt=None, response=None,
            prompt_hash="", latency_ms=10,
            prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0,
        )
        db.insert_step(step)
        db.insert_snapshot(Snapshot(
            id=str(uuid.uuid4()), step_id=step.id,
            state_json=json.dumps(st),
        ))
    return s.id


def test_diff_state_dict():
    d = diff_state({"a": 1}, {"a": 2, "b": 3})
    assert d.modified == {"a": (1, 2)}
    assert d.added == {"b": 3}
    assert d.removed == {}


def test_replay_iterates_with_diffs():
    sid = _seed_session_with_snapshots()
    rsteps = Replay(sid).steps_with_diffs()
    assert len(rsteps) == 4
    # second step should mark counter going 0 -> 1
    assert rsteps[1].diff.modified.get("counter") == (0, 1)
    # third step should mark phase change
    assert rsteps[2].diff.modified.get("phase") == ("init", "search")
    # fourth step should add `result`
    assert rsteps[3].diff.added.get("result") == "ok"


def test_fork_session_clones_history():
    sid = _seed_session_with_snapshots()
    new_sid = fork_session(sid, from_step_index=2)
    assert new_sid != sid
    forked = Replay(new_sid)
    assert len(forked) == 2
    src = db.get_session(sid)
    new_sess = db.get_session(new_sid)
    assert new_sess.metadata.get("forked_from") == src.id
