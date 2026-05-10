"""Sample agent that demonstrates AgentWatchdog without needing API keys.

Running this script populates ~/.watchdog/watchdog.db with a realistic
multi-step session — including an intentional loop (to trigger the
loop_detected anomaly), a tool call, and a token spike.
"""

from __future__ import annotations

import random
import time
import uuid

import watchdog
from watchdog.sdk.capture import CapturedCall
from watchdog.sdk.trace import record_step


def _fake_anthropic_call(model: str, messages: list[dict], *,
                          input_tokens: int, output_tokens: int,
                          text: str = "ok",
                          tool_name: str | None = None,
                          empty: bool = False,
                          latency_ms: float = 120.0) -> CapturedCall:
    """Build a CapturedCall as if the Anthropic SDK had returned it."""
    if empty:
        text = ""
    content = [{"type": "text", "text": text}] if not empty else []
    if tool_name:
        content.append({
            "type": "tool_use",
            "id": f"tool_{uuid.uuid4().hex[:6]}",
            "name": tool_name,
            "input": {"query": text[:32] or "lookup"},
        })

    response = {
        "id": f"msg_{uuid.uuid4().hex[:8]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }

    cc = CapturedCall(
        provider="anthropic",
        model=model,
        prompt=messages,
        response=response,
        text=text,
        tool_calls=[c for c in content if c["type"] == "tool_use"],
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    time.sleep(latency_ms / 1000.0)
    record_step(
        function_name="anthropic.messages.create",
        captured=cc,
        latency_ms=latency_ms,
    )
    return cc


@watchdog.trace(name="research_planner", agent_type="research")
def planner(question: str) -> dict:
    print(f"[planner] {question}")
    msgs = [
        {"role": "system", "content": "You are a careful research planner."},
        {"role": "user", "content": question},
    ]
    cc = _fake_anthropic_call(
        "claude-3-5-sonnet-20241022", msgs,
        input_tokens=420, output_tokens=180,
        text="Plan: 1) gather sources, 2) summarise, 3) compare.",
        latency_ms=240.0,
    )
    return {"plan_text": cc.text, "steps": 3}


@watchdog.trace(name="step_search")
def step_search(query: str) -> list[str]:
    """Demonstrates a loop: same prompt 3 times → loop_detected anomaly."""
    msgs = [
        {"role": "user", "content": f"Search the web for: {query}"},
    ]
    results: list[str] = []
    for _ in range(3):
        cc = _fake_anthropic_call(
            "claude-3-5-haiku-20241022", msgs,
            input_tokens=180, output_tokens=120,
            text="found 3 results",
            tool_name="web_search",
            latency_ms=140.0,
        )
        results.append(cc.text)
    return results


@watchdog.trace(name="step_summarise")
def step_summarise(docs: list[str]) -> str:
    msgs = [
        {"role": "system", "content": "Summarise concisely."},
        {"role": "user", "content": "\n".join(docs)},
    ]
    # token spike: a step using 8x the average
    _fake_anthropic_call(
        "claude-3-5-sonnet-20241022", msgs,
        input_tokens=2400, output_tokens=1600,
        text="A long synthesized summary spanning many tokens.",
        latency_ms=900.0,
    )
    return "summary v1"


@watchdog.trace(name="step_validate")
def step_validate(summary: str) -> str:
    msgs = [{"role": "user", "content": f"Is this summary correct? {summary}"}]
    _fake_anthropic_call(
        "claude-3-5-haiku-20241022", msgs,
        input_tokens=120, output_tokens=40,
        text="yes",
        latency_ms=80.0,
    )
    # demonstrate empty response anomaly
    _fake_anthropic_call(
        "claude-3-5-haiku-20241022", msgs,
        input_tokens=110, output_tokens=0,
        empty=True,
        latency_ms=70.0,
    )
    return "validated"


@watchdog.trace(name="agent_main", agent_type="research")
def main() -> str:
    plan = planner("What are the trade-offs of WAL mode in SQLite?")
    docs = step_search("sqlite WAL mode trade-offs")
    summary = step_summarise(docs)
    return step_validate(summary)


if __name__ == "__main__":
    random.seed(0)
    out = main()
    print(f"[done] {out}")
