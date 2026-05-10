"""SQLite storage engine with schema migrations.

All writes go through this module. WAL mode is enabled to support
concurrent readers and avoid lock contention. Writes are atomic per
transaction.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from watchdog.config import get_config
from watchdog.storage.models import Anomaly, Session, Snapshot, Step, ToolCall

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT,
    agent_type TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    total_cost_usd REAL DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    step_count INTEGER DEFAULT 0,
    anomaly_count INTEGER DEFAULT 0,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at DESC);

CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    parent_id TEXT,
    timestamp TEXT NOT NULL,
    function_name TEXT,
    model TEXT,
    provider TEXT,
    prompt TEXT,
    response TEXT,
    prompt_hash TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    error TEXT,
    extra TEXT,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_steps_session ON steps(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_steps_parent ON steps(parent_id);
CREATE INDEX IF NOT EXISTS idx_steps_hash ON steps(session_id, prompt_hash);

CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT PRIMARY KEY,
    step_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments TEXT,
    result TEXT,
    FOREIGN KEY(step_id) REFERENCES steps(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_tool_calls_step ON tool_calls(step_id);

CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    step_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    FOREIGN KEY(step_id) REFERENCES steps(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_snapshots_step ON snapshots(step_id);

CREATE TABLE IF NOT EXISTS anomalies (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    step_id TEXT,
    rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT,
    fired_at TEXT NOT NULL,
    details TEXT,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    FOREIGN KEY(step_id) REFERENCES steps(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_anomalies_session ON anomalies(session_id, fired_at DESC);
CREATE INDEX IF NOT EXISTS idx_anomalies_rule ON anomalies(rule);
"""


_lock = threading.RLock()
_connections: dict[str, sqlite3.Connection] = {}


def _connect(path: Path) -> sqlite3.Connection:
    """Open and configure a SQLite connection. Cached per path per-thread isn't
    needed since we use check_same_thread=False with a lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path),
        check_same_thread=False,
        timeout=30.0,
        isolation_level=None,  # autocommit; we manage transactions explicitly
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = get_config().db_path
    key = str(db_path)
    with _lock:
        conn = _connections.get(key)
        if conn is None:
            conn = _connect(db_path)
            _migrate(conn)
            _connections[key] = conn
        return conn


def close_all() -> None:
    """Close every cached connection. Safe to call multiple times."""
    with _lock:
        for conn in list(_connections.values()):
            try:
                conn.close()
            except sqlite3.Error:
                pass
        _connections.clear()


def _migrate(conn: sqlite3.Connection) -> None:
    with _lock:
        conn.executescript(SCHEMA_SQL)
        cur = conn.execute("SELECT version FROM schema_version LIMIT 1")
        row = cur.fetchone()
        if row is None:
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        elif row["version"] < SCHEMA_VERSION:
            # Future migrations would run here. v1 is the current baseline.
            conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))


# ---------- helpers ----------

def _dumps(obj: Any) -> str | None:
    if obj is None:
        return None
    try:
        return json.dumps(obj, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(repr(obj))


def _loads(s: str | None) -> Any:
    if s is None or s == "":
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------- write API ----------

def insert_session(s: Session) -> None:
    with _lock:
        conn = get_conn()
        conn.execute(
            """INSERT INTO sessions
            (id, name, agent_type, started_at, ended_at, total_cost_usd,
             total_tokens, step_count, anomaly_count, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                s.id, s.name, s.agent_type, s.started_at, s.ended_at,
                s.total_cost_usd, s.total_tokens, s.step_count,
                s.anomaly_count, _dumps(s.metadata),
            ),
        )


def update_session_end(session_id: str, ended_at: str) -> None:
    with _lock:
        conn = get_conn()
        conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (ended_at, session_id))


def bump_session_totals(session_id: str, cost_usd: float, tokens: int,
                        anomalies_added: int = 0, steps_added: int = 1) -> None:
    """Increment session-level rollups. ``steps_added`` defaults to 1
    because most callers are recording a new step; pass 0 when only
    bumping the anomaly counter."""
    with _lock:
        conn = get_conn()
        conn.execute(
            """UPDATE sessions SET
                total_cost_usd = total_cost_usd + ?,
                total_tokens = total_tokens + ?,
                step_count = step_count + ?,
                anomaly_count = anomaly_count + ?
               WHERE id = ?""",
            (cost_usd, tokens, steps_added, anomalies_added, session_id),
        )


def insert_step(step: Step) -> None:
    with _lock:
        conn = get_conn()
        conn.execute(
            """INSERT INTO steps
            (id, session_id, parent_id, timestamp, function_name, model, provider,
             prompt, response, prompt_hash, latency_ms,
             prompt_tokens, completion_tokens, total_tokens, cost_usd, error, extra)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                step.id, step.session_id, step.parent_id, step.timestamp,
                step.function_name, step.model, step.provider,
                _dumps(step.prompt), _dumps(step.response),
                step.prompt_hash, step.latency_ms,
                step.prompt_tokens, step.completion_tokens, step.total_tokens,
                step.cost_usd, step.error, _dumps(step.extra),
            ),
        )


def insert_tool_call(tc: ToolCall) -> None:
    with _lock:
        conn = get_conn()
        conn.execute(
            "INSERT INTO tool_calls (id, step_id, tool_name, arguments, result) VALUES (?, ?, ?, ?, ?)",
            (tc.id, tc.step_id, tc.tool_name, _dumps(tc.arguments), _dumps(tc.result)),
        )


def insert_snapshot(snap: Snapshot) -> None:
    with _lock:
        conn = get_conn()
        conn.execute(
            "INSERT INTO snapshots (id, step_id, state_json) VALUES (?, ?, ?)",
            (snap.id, snap.step_id, snap.state_json),
        )


def insert_anomaly(a: Anomaly) -> None:
    with _lock:
        conn = get_conn()
        conn.execute(
            """INSERT INTO anomalies
                (id, session_id, step_id, rule, severity, message, fired_at, details)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                a.id, a.session_id, a.step_id, a.rule, a.severity,
                a.message, a.fired_at, _dumps(a.details),
            ),
        )


# ---------- read API ----------

def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"],
        name=row["name"],
        agent_type=row["agent_type"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        total_cost_usd=row["total_cost_usd"] or 0.0,
        total_tokens=row["total_tokens"] or 0,
        step_count=row["step_count"] or 0,
        anomaly_count=row["anomaly_count"] or 0,
        metadata=_loads(row["metadata"]) or {},
    )


def _row_to_step(row: sqlite3.Row) -> Step:
    return Step(
        id=row["id"],
        session_id=row["session_id"],
        parent_id=row["parent_id"],
        timestamp=row["timestamp"],
        function_name=row["function_name"],
        model=row["model"],
        provider=row["provider"],
        prompt=_loads(row["prompt"]),
        response=_loads(row["response"]),
        prompt_hash=row["prompt_hash"] or "",
        latency_ms=row["latency_ms"] or 0.0,
        prompt_tokens=row["prompt_tokens"] or 0,
        completion_tokens=row["completion_tokens"] or 0,
        total_tokens=row["total_tokens"] or 0,
        cost_usd=row["cost_usd"] or 0.0,
        error=row["error"],
        extra=_loads(row["extra"]) or {},
    )


def _row_to_tool_call(row: sqlite3.Row) -> ToolCall:
    return ToolCall(
        id=row["id"],
        step_id=row["step_id"],
        tool_name=row["tool_name"],
        arguments=_loads(row["arguments"]),
        result=_loads(row["result"]),
    )


def _row_to_anomaly(row: sqlite3.Row) -> Anomaly:
    return Anomaly(
        id=row["id"],
        session_id=row["session_id"],
        step_id=row["step_id"],
        rule=row["rule"],
        severity=row["severity"],
        message=row["message"] or "",
        fired_at=row["fired_at"],
        details=_loads(row["details"]) or {},
    )


def list_sessions(limit: int = 50) -> list[Session]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
        (limit,),
    )
    return [_row_to_session(r) for r in cur.fetchall()]


def get_session(session_id: str) -> Session | None:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
    row = cur.fetchone()
    return _row_to_session(row) if row else None


def find_session_by_prefix(prefix: str) -> Session | None:
    """Allow shortened IDs in the CLI."""
    conn = get_conn()
    if len(prefix) >= 36:  # full UUID
        return get_session(prefix)
    cur = conn.execute(
        "SELECT * FROM sessions WHERE id LIKE ? ORDER BY started_at DESC LIMIT 2",
        (prefix + "%",),
    )
    rows = cur.fetchall()
    if len(rows) == 1:
        return _row_to_session(rows[0])
    return None


def list_steps(session_id: str) -> list[Step]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT * FROM steps WHERE session_id = ? ORDER BY timestamp ASC",
        (session_id,),
    )
    return [_row_to_step(r) for r in cur.fetchall()]


def get_step(step_id: str) -> Step | None:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM steps WHERE id = ?", (step_id,))
    row = cur.fetchone()
    return _row_to_step(row) if row else None


def list_tool_calls(step_id: str) -> list[ToolCall]:
    conn = get_conn()
    cur = conn.execute("SELECT * FROM tool_calls WHERE step_id = ?", (step_id,))
    return [_row_to_tool_call(r) for r in cur.fetchall()]


def get_snapshot(step_id: str) -> Snapshot | None:
    conn = get_conn()
    cur = conn.execute(
        "SELECT * FROM snapshots WHERE step_id = ? ORDER BY id LIMIT 1",
        (step_id,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return Snapshot(id=row["id"], step_id=row["step_id"], state_json=row["state_json"])


def list_anomalies(session_id: str | None = None, limit: int = 200) -> list[Anomaly]:
    conn = get_conn()
    if session_id:
        cur = conn.execute(
            "SELECT * FROM anomalies WHERE session_id = ? ORDER BY fired_at DESC LIMIT ?",
            (session_id, limit),
        )
    else:
        cur = conn.execute(
            "SELECT * FROM anomalies ORDER BY fired_at DESC LIMIT ?",
            (limit,),
        )
    return [_row_to_anomaly(r) for r in cur.fetchall()]


def session_stats(session_id: str) -> dict[str, Any]:
    conn = get_conn()
    cur = conn.execute(
        """SELECT
            AVG(latency_ms) AS avg_latency,
            AVG(total_tokens) AS avg_tokens,
            SUM(total_tokens) AS sum_tokens,
            SUM(cost_usd) AS sum_cost,
            COUNT(*) AS step_count
           FROM steps WHERE session_id = ?""",
        (session_id,),
    )
    row = cur.fetchone()
    return {
        "avg_latency": row["avg_latency"] or 0.0,
        "avg_tokens": row["avg_tokens"] or 0.0,
        "sum_tokens": row["sum_tokens"] or 0,
        "sum_cost": row["sum_cost"] or 0.0,
        "step_count": row["step_count"] or 0,
    }


def steps_with_prompt_hash(session_id: str, prompt_hash: str) -> int:
    conn = get_conn()
    cur = conn.execute(
        "SELECT COUNT(*) AS c FROM steps WHERE session_id = ? AND prompt_hash = ?",
        (session_id, prompt_hash),
    )
    return cur.fetchone()["c"]


def recent_steps(session_id: str, limit: int = 10) -> list[Step]:
    conn = get_conn()
    cur = conn.execute(
        "SELECT * FROM steps WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
        (session_id, limit),
    )
    return [_row_to_step(r) for r in cur.fetchall()]


def step_depth(step_id: str | None) -> int:
    """Count parent links up to root."""
    if not step_id:
        return 0
    conn = get_conn()
    depth = 0
    current: str | None = step_id
    seen: set[str] = set()
    while current and current not in seen and depth < 10_000:
        seen.add(current)
        cur = conn.execute("SELECT parent_id FROM steps WHERE id = ?", (current,))
        row = cur.fetchone()
        if not row or not row["parent_id"]:
            break
        current = row["parent_id"]
        depth += 1
    return depth


# ---------- maintenance ----------

def purge_older_than(days: int) -> int:
    """Delete sessions started more than `days` days ago. Returns count."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="milliseconds")
    with _lock:
        conn = get_conn()
        cur = conn.execute("SELECT id FROM sessions WHERE started_at < ?", (cutoff,))
        ids = [r["id"] for r in cur.fetchall()]
        for sid in ids:
            conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        return len(ids)


def delete_session(session_id: str) -> bool:
    with _lock:
        conn = get_conn()
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


def db_size_bytes() -> int:
    path = get_config().db_path
    try:
        return path.stat().st_size
    except OSError:
        return 0
