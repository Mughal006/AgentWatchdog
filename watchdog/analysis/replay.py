"""Replay engine: reconstruct any past session step-by-step.

The replay engine reads steps + snapshots from storage and presents
them either via an interactive terminal walker or programmatically via
``Replay`` (used by the web UI and tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from watchdog.storage import db
from watchdog.storage.models import Snapshot, Step


@dataclass
class ReplayStep:
    index: int
    step: Step
    snapshot: Snapshot | None
    diff: "StateDiff"


@dataclass
class StateDiff:
    added: dict[str, Any]
    modified: dict[str, tuple[Any, Any]]  # key -> (old, new)
    removed: dict[str, Any]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.modified or self.removed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": self.added,
            "modified": {k: {"old": o, "new": n} for k, (o, n) in self.modified.items()},
            "removed": self.removed,
        }


def diff_state(prev: Any, curr: Any) -> StateDiff:
    if not isinstance(prev, dict) or not isinstance(curr, dict):
        # Non-dict states: just report a wholesale replacement, if changed.
        if prev == curr:
            return StateDiff(added={}, modified={}, removed={})
        return StateDiff(
            added={"_root": curr} if prev is None else {},
            modified={} if prev is None else {"_root": (prev, curr)},
            removed={},
        )
    added = {k: v for k, v in curr.items() if k not in prev}
    removed = {k: v for k, v in prev.items() if k not in curr}
    modified: dict[str, tuple[Any, Any]] = {}
    for k in curr:
        if k in prev and prev[k] != curr[k]:
            modified[k] = (prev[k], curr[k])
    return StateDiff(added=added, modified=modified, removed=removed)


class Replay:
    """In-memory representation of a session for replay."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.session = db.get_session(session_id)
        if self.session is None:
            raise ValueError(f"Session {session_id} not found")
        self.steps: list[Step] = db.list_steps(session_id)
        self.snapshots: dict[str, Snapshot] = {}
        for s in self.steps:
            snap = db.get_snapshot(s.id)
            if snap is not None:
                self.snapshots[s.id] = snap

    def __len__(self) -> int:
        return len(self.steps)

    def iter_with_diffs(self) -> Iterator[ReplayStep]:
        prev_state: Any = {}
        for i, step in enumerate(self.steps):
            snap = self.snapshots.get(step.id)
            curr_state: Any = {}
            if snap is not None:
                curr_state = snap.state if snap.state is not None else {}
            diff = diff_state(prev_state, curr_state)
            yield ReplayStep(index=i, step=step, snapshot=snap, diff=diff)
            prev_state = curr_state

    def steps_with_diffs(self) -> list[ReplayStep]:
        return list(self.iter_with_diffs())

    def at(self, index: int) -> ReplayStep:
        steps = self.steps_with_diffs()
        if index < 0 or index >= len(steps):
            raise IndexError(f"Step index {index} out of range (0..{len(steps) - 1})")
        return steps[index]


def _format_value(v: Any, max_len: int = 200) -> str:
    s = repr(v)
    if len(s) > max_len:
        s = s[:max_len] + "...(truncated)"
    return s


def render_diff_text(diff: StateDiff) -> str:
    if diff.is_empty:
        return "(no state change)"
    lines: list[str] = []
    for k, v in diff.added.items():
        lines.append(f"  + {k}: {_format_value(v)}")
    for k, (old, new) in diff.modified.items():
        lines.append(f"  ~ {k}: {_format_value(old)} -> {_format_value(new)}")
    for k, v in diff.removed.items():
        lines.append(f"  - {k}: {_format_value(v)}")
    return "\n".join(lines)


def fork_session(session_id: str, from_step_index: int) -> str:
    """Branch-and-rerun helper: clone a session up to ``from_step_index``.

    This creates a *new* session whose history is identical to the original
    up to (but not including) the given step. The caller is then responsible
    for re-running the agent from this fork. (See PRD FR-12.)

    Returns the new session ID.
    """
    import uuid as _uuid

    from watchdog.storage.models import Session as _Session, Step as _Step, Snapshot as _Snapshot

    src = Replay(session_id)
    if from_step_index < 0 or from_step_index > len(src):
        raise IndexError(f"Step index out of range: {from_step_index}")

    new_id = str(_uuid.uuid4())
    db.insert_session(_Session(
        id=new_id,
        name=(src.session.name or session_id) + ":fork",
        agent_type=src.session.agent_type,
        started_at=db.now_iso(),
        metadata={"forked_from": session_id, "fork_index": from_step_index},
    ))
    for step in src.steps[:from_step_index]:
        new_step_id = str(_uuid.uuid4())
        db.insert_step(_Step(
            id=new_step_id,
            session_id=new_id,
            parent_id=None,
            timestamp=step.timestamp,
            function_name=step.function_name,
            model=step.model,
            provider=step.provider,
            prompt=step.prompt,
            response=step.response,
            prompt_hash=step.prompt_hash,
            latency_ms=step.latency_ms,
            prompt_tokens=step.prompt_tokens,
            completion_tokens=step.completion_tokens,
            total_tokens=step.total_tokens,
            cost_usd=step.cost_usd,
            error=step.error,
            extra=step.extra,
        ))
        snap = src.snapshots.get(step.id)
        if snap is not None:
            db.insert_snapshot(_Snapshot(
                id=str(_uuid.uuid4()),
                step_id=new_step_id,
                state_json=snap.state_json,
            ))
        db.bump_session_totals(new_id, cost_usd=step.cost_usd, tokens=step.total_tokens)
    return new_id
