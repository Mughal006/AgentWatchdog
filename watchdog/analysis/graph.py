"""Trace graph builder and cross-run diff."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from watchdog.storage import db
from watchdog.storage.models import Step


@dataclass
class GraphNode:
    id: str
    parent_id: str | None
    label: str
    function_name: str | None
    model: str | None
    provider: str | None
    latency_ms: float
    total_tokens: int
    cost_usd: float
    error: str | None
    timestamp: str
    anomalies: list[str] = field(default_factory=list)


@dataclass
class TraceGraph:
    session_id: str
    nodes: list[GraphNode]
    edges: list[tuple[str, str]]  # (parent, child)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "nodes": [n.__dict__ for n in self.nodes],
            "edges": [{"source": p, "target": c} for p, c in self.edges],
        }

    def to_dot(self) -> str:
        lines = [f'digraph "session_{self.session_id}" {{',
                 '  rankdir=TB;',
                 '  node [shape=box, fontname="Helvetica"];']
        for n in self.nodes:
            attrs = []
            label = n.label.replace('"', '\\"')
            if n.error:
                color = "red"
            elif n.anomalies:
                color = "orange"
            elif n.model:
                color = "lightblue"
            else:
                color = "white"
            attrs.append(f'label="{label}"')
            attrs.append(f'fillcolor="{color}"')
            attrs.append('style="filled,rounded"')
            lines.append(f'  "{n.id}" [{", ".join(attrs)}];')
        for parent, child in self.edges:
            lines.append(f'  "{parent}" -> "{child}";')
        lines.append("}")
        return "\n".join(lines)


def build_graph(session_id: str) -> TraceGraph:
    steps = db.list_steps(session_id)
    anomalies = db.list_anomalies(session_id)
    anomalies_by_step: dict[str, list[str]] = {}
    for a in anomalies:
        if a.step_id:
            anomalies_by_step.setdefault(a.step_id, []).append(a.rule)

    step_ids = {s.id for s in steps}

    nodes: list[GraphNode] = []
    edges: list[tuple[str, str]] = []
    for s in steps:
        label = s.function_name or s.model or "step"
        if s.model:
            label += f"\n{s.model}"
        if s.total_tokens:
            label += f"\n{s.total_tokens} tok"
        if s.cost_usd:
            label += f" ${s.cost_usd:.4f}"
        nodes.append(GraphNode(
            id=s.id,
            parent_id=s.parent_id,
            label=label,
            function_name=s.function_name,
            model=s.model,
            provider=s.provider,
            latency_ms=s.latency_ms,
            total_tokens=s.total_tokens,
            cost_usd=s.cost_usd,
            error=s.error,
            timestamp=s.timestamp,
            anomalies=anomalies_by_step.get(s.id, []),
        ))
        if s.parent_id and s.parent_id in step_ids:
            edges.append((s.parent_id, s.id))

    return TraceGraph(session_id=session_id, nodes=nodes, edges=edges)


# ---------- cross-run diff ----------

@dataclass
class GraphDiff:
    session_a: str
    session_b: str
    structure_a: list[str]
    structure_b: list[str]
    only_in_a: list[str]
    only_in_b: list[str]
    common: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


def _structure_signature(steps: list[Step]) -> list[str]:
    """Reduce a session to a structural signature for diffing.

    Each step contributes a "kind:name" token. Two sessions have the
    same structure iff their token lists are equal."""
    out: list[str] = []
    for s in steps:
        if s.model:
            out.append(f"llm:{s.provider}:{s.model}")
        elif s.function_name:
            out.append(f"fn:{s.function_name}")
        else:
            out.append("step")
    return out


def diff_sessions(session_a: str, session_b: str) -> GraphDiff:
    sa = db.list_steps(session_a)
    sb = db.list_steps(session_b)
    struct_a = _structure_signature(sa)
    struct_b = _structure_signature(sb)
    set_a = set(struct_a)
    set_b = set(struct_b)
    return GraphDiff(
        session_a=session_a,
        session_b=session_b,
        structure_a=struct_a,
        structure_b=struct_b,
        only_in_a=sorted(set_a - set_b),
        only_in_b=sorted(set_b - set_a),
        common=sorted(set_a & set_b),
    )
