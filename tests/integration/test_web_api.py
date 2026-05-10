"""Integration tests against the FastAPI app."""

from __future__ import annotations

from fastapi.testclient import TestClient

import watchdog
from watchdog.api.server import app
from watchdog.sdk.capture import CapturedCall
from watchdog.sdk.trace import record_step
from watchdog.storage import db


def _seed_one_session() -> str:
    with watchdog.session("ui-seed") as sid:
        record_step(
            function_name="anthropic.messages.create",
            captured=CapturedCall(
                provider="anthropic",
                model="claude-3-5-sonnet-20241022",
                prompt=[{"role": "user", "content": "hello"}],
                response={"content": [{"type": "text", "text": "hi"}]},
                text="hi",
                prompt_tokens=20, completion_tokens=5, total_tokens=25,
            ),
            latency_ms=42.0,
        )
    return sid


def test_health():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.text == "ok"


def test_dashboard_renders():
    client = TestClient(app)
    _seed_one_session()
    r = client.get("/")
    assert r.status_code == 200
    assert "Dashboard" in r.text
    assert "ui-seed" in r.text


def test_session_detail_renders_graph_json():
    sid = _seed_one_session()
    client = TestClient(app)
    r = client.get(f"/sessions/{sid}")
    assert r.status_code == 200
    assert sid in r.text


def test_api_replay_endpoint():
    sid = _seed_one_session()
    client = TestClient(app)
    r = client.get(f"/api/sessions/{sid}/replay")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid
    assert len(body["steps"]) >= 1


def test_api_anomalies_endpoint():
    _seed_one_session()
    client = TestClient(app)
    r = client.get("/api/anomalies")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
