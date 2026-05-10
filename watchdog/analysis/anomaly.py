"""Anomaly detection engine.

Eight built-in rules + a ``register_rule`` API for custom checks.
Each rule receives the just-recorded ``Step`` plus the session history
and returns a list of ``Anomaly`` objects (often zero or one).
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from watchdog.config import get_config
from watchdog.storage import db
from watchdog.storage.models import Anomaly, Step

# A rule is a callable taking (step, history) and returning anomalies.
RuleFn = Callable[[Step, list[Step]], list[Anomaly]]

_rules: list[tuple[str, RuleFn, bool]] = []  # (name, fn, enabled)
_recent_retries: dict[tuple[str, str], list[float]] = defaultdict(list)


def register_rule(name: str, fn: RuleFn, *, enabled: bool = True) -> None:
    """Register a custom rule. Existing names are replaced."""
    global _rules
    _rules = [(n, f, e) for (n, f, e) in _rules if n != name]
    _rules.append((name, fn, enabled))


def disable_rule(name: str) -> None:
    global _rules
    _rules = [(n, f, False) if n == name else (n, f, e) for (n, f, e) in _rules]


def enable_rule(name: str) -> None:
    global _rules
    _rules = [(n, f, True) if n == name else (n, f, e) for (n, f, e) in _rules]


def list_rules() -> list[tuple[str, bool]]:
    return [(n, e) for (n, _, e) in _rules]


def _new_anomaly(step: Step, rule: str, severity: str, message: str,
                 details: dict | None = None) -> Anomaly:
    return Anomaly(
        id=str(uuid.uuid4()),
        session_id=step.session_id,
        step_id=step.id,
        rule=rule,
        severity=severity,
        message=message,
        fired_at=db.now_iso(),
        details=details or {},
    )


# ---------- built-in rules ----------

def rule_loop_detected(step: Step, history: list[Step]) -> list[Anomaly]:
    if not step.prompt_hash:
        return []
    occurrences = 1 + sum(1 for s in history if s.prompt_hash == step.prompt_hash)
    if occurrences >= 3:
        return [_new_anomaly(
            step, "loop_detected", "high",
            f"Same prompt hash seen {occurrences} times in this session",
            details={"prompt_hash": step.prompt_hash, "occurrences": occurrences},
        )]
    return []


def rule_hallucinated_tool(step: Step, history: list[Step]) -> list[Anomaly]:
    """Fire if a tool call uses a name not present in any registered tool schema.

    Tool schemas are read from ``step.extra['tool_schema_names']`` which the
    user can pass through. If absent, this rule is a no-op (we have nothing to
    compare against)."""
    schema_names = (step.extra or {}).get("tool_schema_names")
    if not schema_names:
        return []
    bad: list[str] = []
    for tc in db.list_tool_calls(step.id):
        if tc.tool_name not in schema_names:
            bad.append(tc.tool_name)
    if bad:
        return [_new_anomaly(
            step, "hallucinated_tool", "high",
            f"Model called unregistered tool(s): {', '.join(bad)}",
            details={"tools": bad, "registered": list(schema_names)},
        )]
    return []


def rule_cost_threshold(step: Step, history: list[Step]) -> list[Anomaly]:
    threshold = get_config().cost_threshold_usd
    sess = db.get_session(step.session_id)
    if not sess:
        return []
    total_after = (sess.total_cost_usd or 0.0) + step.cost_usd
    total_before = sess.total_cost_usd or 0.0
    if total_before < threshold <= total_after:
        return [_new_anomaly(
            step, "cost_threshold", "medium",
            f"Session cost crossed ${threshold:.2f} threshold "
            f"(now ${total_after:.4f})",
            details={"threshold_usd": threshold, "total_usd": total_after},
        )]
    return []


def rule_token_spike(step: Step, history: list[Step]) -> list[Anomaly]:
    if not history or step.total_tokens == 0:
        return []
    token_history = [s.total_tokens for s in history if s.total_tokens > 0]
    if len(token_history) < 3:
        return []
    avg = sum(token_history) / len(token_history)
    if avg > 0 and step.total_tokens > 5 * avg:
        return [_new_anomaly(
            step, "token_spike", "medium",
            f"Step used {step.total_tokens} tokens — > 5x rolling avg ({avg:.0f})",
            details={"step_tokens": step.total_tokens, "avg_tokens": avg},
        )]
    return []


def rule_excessive_depth(step: Step, history: list[Step]) -> list[Anomaly]:
    depth = db.step_depth(step.parent_id)
    if depth >= 20:
        return [_new_anomaly(
            step, "excessive_depth", "medium",
            f"Step nested {depth + 1} levels deep",
            details={"depth": depth + 1},
        )]
    return []


def rule_latency_anomaly(step: Step, history: list[Step]) -> list[Anomaly]:
    if not history or step.latency_ms <= 0:
        return []
    lats = [s.latency_ms for s in history if s.latency_ms > 0]
    if len(lats) < 3:
        return []
    avg = sum(lats) / len(lats)
    if avg > 0 and step.latency_ms > 3 * avg:
        return [_new_anomaly(
            step, "latency_anomaly", "low",
            f"Step latency {step.latency_ms:.0f}ms — > 3x rolling avg ({avg:.0f}ms)",
            details={"step_latency_ms": step.latency_ms, "avg_latency_ms": avg},
        )]
    return []


def rule_empty_response(step: Step, history: list[Step]) -> list[Anomaly]:
    """Fire if the response from the model contains no usable content.

    Only applicable to LLM-call steps (i.e. those with a model set)."""
    if not step.model:
        return []
    resp = step.response or {}
    if not isinstance(resp, dict):
        return []

    text = ""
    if step.provider == "anthropic":
        for block in resp.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                text += block.get("text") or ""
    elif step.provider == "openai":
        choices = resp.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            text = msg.get("content") or ""
    else:
        text = str(resp.get("text") or "")

    if not text.strip():
        return [_new_anomaly(
            step, "empty_response", "low",
            "Model returned an empty / whitespace-only response",
            details={"provider": step.provider, "model": step.model},
        )]
    return []


def rule_rapid_retry(step: Step, history: list[Step]) -> list[Anomaly]:
    """Fire if the same prompt_hash retries > 3 times within 10s."""
    key = (step.session_id, step.prompt_hash or step.function_name or "")
    now = time.time()
    bucket = _recent_retries[key]
    bucket.append(now)
    cutoff = now - 10.0
    bucket[:] = [t for t in bucket if t >= cutoff]
    if len(bucket) > 3:
        return [_new_anomaly(
            step, "rapid_retry", "high",
            f"Step retried {len(bucket)}x within 10s",
            details={"retries": len(bucket), "key": key[1]},
        )]
    return []


# Register defaults at module load
register_rule("loop_detected", rule_loop_detected)
register_rule("hallucinated_tool", rule_hallucinated_tool)
register_rule("cost_threshold", rule_cost_threshold)
register_rule("token_spike", rule_token_spike)
register_rule("excessive_depth", rule_excessive_depth)
register_rule("latency_anomaly", rule_latency_anomaly)
register_rule("empty_response", rule_empty_response)
register_rule("rapid_retry", rule_rapid_retry)


# ---------- engine entry point ----------

def evaluate_step(step: Step) -> list[Anomaly]:
    """Run every enabled rule against the step. Returns all anomalies fired."""
    history = [s for s in db.list_steps(step.session_id) if s.id != step.id]
    out: list[Anomaly] = []
    for name, fn, enabled in _rules:
        if not enabled:
            continue
        try:
            out.extend(fn(step, history))
        except Exception as e:  # noqa: BLE001
            out.append(_new_anomaly(
                step, "rule_error", "low",
                f"Rule {name!r} raised: {type(e).__name__}: {e}",
                details={"rule": name},
            ))
    return out
