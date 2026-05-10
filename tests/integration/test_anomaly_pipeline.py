"""End-to-end test: anomalies fire from the @trace pipeline."""

from __future__ import annotations

import watchdog
from watchdog.sdk.capture import CapturedCall
from watchdog.sdk.trace import record_step
from watchdog.storage import db


def _emit_llm_step(prompt_hash_seed: str, tokens: int = 100, cost: float = 0.001):
    record_step(
        function_name="anthropic.messages.create",
        captured=CapturedCall(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            prompt=[{"role": "user", "content": prompt_hash_seed}],
            response={"content": [{"type": "text", "text": "ok"}]},
            text="ok",
            prompt_tokens=tokens // 2, completion_tokens=tokens // 2,
            total_tokens=tokens,
        ),
        latency_ms=50.0,
    )


def test_loop_anomaly_fires_for_repeated_prompts():
    with watchdog.session("loopy"):
        for _ in range(4):
            _emit_llm_step("same prompt")

    anomalies = db.list_anomalies()
    assert any(a.rule == "loop_detected" for a in anomalies)


def test_cost_threshold_anomaly_fires():
    from watchdog.config import get_config

    cfg = get_config()
    cfg.cost_threshold_usd = 0.001  # very low so it triggers

    with watchdog.session("expensive"):
        # Each step costs ~0.0006 (claude-3-5-sonnet pricing on 50/50 tokens)
        for _ in range(4):
            _emit_llm_step("p", tokens=200)

    anomalies = db.list_anomalies()
    assert any(a.rule == "cost_threshold" for a in anomalies)


def test_session_totals_updated():
    with watchdog.session("counts") as sid:
        for _ in range(3):
            _emit_llm_step("p", tokens=100)

    sess = db.get_session(sid)
    assert sess is not None
    assert sess.total_tokens == 300
    assert sess.step_count == 3
