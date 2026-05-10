"""Field extraction from Anthropic / OpenAI response objects.

Both SDKs return dataclass-like objects with a ``model_dump`` method or
plain dicts. This module normalises them into a common shape.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CapturedCall:
    """Normalised view of an LLM call."""

    provider: str = "unknown"
    model: str | None = None
    prompt: list[dict[str, Any]] = field(default_factory=list)
    response: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def _to_dict(obj: Any) -> Any:
    """Best-effort conversion of SDK response objects to a JSON-safe dict."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    # pydantic-like
    for method in ("model_dump", "to_dict", "dict"):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                return _to_dict(fn())
            except Exception:  # noqa: BLE001 - best effort
                pass
    if hasattr(obj, "__dict__"):
        return {k: _to_dict(v) for k, v in vars(obj).items() if not k.startswith("_")}
    try:
        return repr(obj)
    except Exception:  # noqa: BLE001
        return None


def normalise_messages(messages: Any) -> list[dict[str, Any]]:
    msgs = _to_dict(messages)
    if not isinstance(msgs, list):
        return []
    out: list[dict[str, Any]] = []
    for m in msgs:
        if isinstance(m, dict):
            out.append(m)
        else:
            out.append({"role": "unknown", "content": str(m)})
    return out


def hash_prompt(prompt: list[dict[str, Any]]) -> str:
    try:
        serialised = json.dumps(prompt, sort_keys=True, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        serialised = repr(prompt)
    return hashlib.sha256(serialised.encode("utf-8")).hexdigest()[:16]


# ---------- Anthropic ----------

def capture_anthropic(messages: Any, response: Any, model_arg: str | None = None) -> CapturedCall:
    """Extract a CapturedCall from an Anthropic Messages API result."""
    cc = CapturedCall(provider="anthropic")
    cc.prompt = normalise_messages(messages)

    resp = _to_dict(response) or {}
    cc.response = resp

    cc.model = resp.get("model") or model_arg

    usage = resp.get("usage") or {}
    cc.prompt_tokens = int(usage.get("input_tokens") or 0)
    cc.completion_tokens = int(usage.get("output_tokens") or 0)
    cc.total_tokens = cc.prompt_tokens + cc.completion_tokens

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in resp.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            t = block.get("text") or ""
            if t:
                text_parts.append(t)
        elif btype == "tool_use":
            tool_calls.append({
                "id": block.get("id"),
                "name": block.get("name"),
                "input": block.get("input"),
            })
    cc.text = "\n".join(text_parts).strip()
    cc.tool_calls = tool_calls
    return cc


# ---------- OpenAI ----------

def capture_openai(messages: Any, response: Any, model_arg: str | None = None) -> CapturedCall:
    """Extract a CapturedCall from an OpenAI ChatCompletion result."""
    cc = CapturedCall(provider="openai")
    cc.prompt = normalise_messages(messages)

    resp = _to_dict(response) or {}
    cc.response = resp

    cc.model = resp.get("model") or model_arg

    usage = resp.get("usage") or {}
    cc.prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cc.completion_tokens = int(usage.get("completion_tokens") or 0)
    cc.total_tokens = int(usage.get("total_tokens") or (cc.prompt_tokens + cc.completion_tokens))

    text = ""
    tool_calls: list[dict[str, Any]] = []
    choices = resp.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            tool_calls.append({
                "id": tc.get("id"),
                "name": fn.get("name"),
                "input": args,
            })
    cc.text = (text or "").strip()
    cc.tool_calls = tool_calls
    return cc
