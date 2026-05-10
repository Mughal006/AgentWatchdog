"""Dataclass models matching the SQLite schema."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    id: str
    name: str | None
    agent_type: str | None
    started_at: str
    ended_at: str | None = None
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    step_count: int = 0
    anomaly_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Step:
    id: str
    session_id: str
    parent_id: str | None
    timestamp: str
    function_name: str | None
    model: str | None
    provider: str | None
    prompt: list[dict[str, Any]] | None
    response: dict[str, Any] | None
    prompt_hash: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    id: str
    step_id: str
    tool_name: str
    arguments: dict[str, Any] | str
    result: Any | None = None


@dataclass
class Snapshot:
    id: str
    step_id: str
    state_json: str  # serialised JSON

    @property
    def state(self) -> Any:
        try:
            return json.loads(self.state_json)
        except json.JSONDecodeError:
            return None


@dataclass
class Anomaly:
    id: str
    session_id: str
    step_id: str | None
    rule: str
    severity: str  # low | medium | high
    message: str
    fired_at: str
    details: dict[str, Any] = field(default_factory=dict)
