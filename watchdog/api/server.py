"""FastAPI server hosting the local web UI + JSON API."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from watchdog.analysis.graph import build_graph, diff_sessions
from watchdog.analysis.replay import Replay, render_diff_text
from watchdog.config import get_config
from watchdog.storage import db

UI_ROOT = Path(__file__).resolve().parent.parent / "ui"
TEMPLATES_DIR = UI_ROOT / "templates"
STATIC_DIR = UI_ROOT / "static"

app = FastAPI(title="AgentWatchdog", version="1.0.0")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _shorten(s: str | None, n: int = 8) -> str:
    return (s or "")[:n]


def _fmt_dt(s: str) -> str:
    return s.replace("T", " ")[:19] if s else ""


templates.env.filters["short"] = _shorten
templates.env.filters["fmt_dt"] = _fmt_dt


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------- HTML pages ----------

@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    sessions = db.list_sessions(limit=10)
    total_sessions = len(db.list_sessions(limit=10_000))
    total_cost = sum(s.total_cost_usd for s in db.list_sessions(limit=10_000))
    total_anomalies = sum(s.anomaly_count for s in db.list_sessions(limit=10_000))

    # sparkline = sessions per day (last 14 days)
    by_day: Counter[str] = Counter()
    for s in db.list_sessions(limit=1000):
        by_day[s.started_at[:10]] += 1
    sparkline_days = sorted(by_day.keys())[-14:]
    sparkline = [by_day[d] for d in sparkline_days]

    return templates.TemplateResponse(request, "dashboard.html", {
        "sessions": sessions,
        "total_sessions": total_sessions,
        "total_cost": total_cost,
        "total_anomalies": total_anomalies,
        "sparkline": sparkline,
        "sparkline_days": sparkline_days,
    })


@app.get("/sessions", response_class=HTMLResponse)
def sessions_page(request: Request):
    sessions = db.list_sessions(limit=200)
    return templates.TemplateResponse(request, "sessions.html", {
        "sessions": sessions,
    })


@app.get("/sessions/{session_id}", response_class=HTMLResponse)
def session_detail(request: Request, session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404)
    steps = db.list_steps(session_id)
    anomalies = db.list_anomalies(session_id)
    graph = build_graph(session_id)
    return templates.TemplateResponse(request, "session_detail.html", {
        "session": sess,
        "steps": steps,
        "anomalies": anomalies,
        "graph_json": json.dumps(graph.to_dict(), default=str),
    })


@app.get("/sessions/{session_id}/replay", response_class=HTMLResponse)
def session_replay(request: Request, session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404)
    replay = Replay(session_id)
    rsteps = replay.steps_with_diffs()
    return templates.TemplateResponse(request, "replay.html", {
        "session": sess,
        "rsteps": rsteps,
        "render_diff": render_diff_text,
    })


@app.get("/anomalies", response_class=HTMLResponse)
def anomalies_page(request: Request):
    items = db.list_anomalies(limit=500)
    return templates.TemplateResponse(request, "anomalies.html", {
        "anomalies": items,
    })


@app.get("/cost", response_class=HTMLResponse)
def cost_page(request: Request):
    sessions = db.list_sessions(limit=5000)
    by_day_cost: defaultdict[str, float] = defaultdict(float)
    by_model_cost: defaultdict[str, float] = defaultdict(float)
    by_model_tokens: defaultdict[str, int] = defaultdict(int)
    total_cost = 0.0
    total_tokens = 0
    for s in sessions:
        by_day_cost[s.started_at[:10]] += s.total_cost_usd or 0.0
        total_cost += s.total_cost_usd or 0.0
        total_tokens += s.total_tokens or 0

    # per-model breakdown across all steps
    conn = db.get_conn()
    cur = conn.execute(
        """SELECT model, SUM(cost_usd) AS cost, SUM(total_tokens) AS tokens
           FROM steps WHERE model IS NOT NULL GROUP BY model"""
    )
    for row in cur.fetchall():
        by_model_cost[row["model"]] = row["cost"] or 0.0
        by_model_tokens[row["model"]] = row["tokens"] or 0

    timeline_days = sorted(by_day_cost.keys())
    timeline_cost = [by_day_cost[d] for d in timeline_days]

    return templates.TemplateResponse(request, "cost.html", {
        "total_cost": total_cost,
        "total_tokens": total_tokens,
        "timeline_days": timeline_days,
        "timeline_cost": timeline_cost,
        "by_model": [
            {"model": m, "cost": by_model_cost[m], "tokens": by_model_tokens[m]}
            for m in by_model_cost.keys()
        ],
    })


@app.get("/diff", response_class=HTMLResponse)
def diff_page(request: Request, a: str | None = None, b: str | None = None):
    sessions = db.list_sessions(limit=200)
    diff = None
    graph_a = graph_b = None
    if a and b:
        diff = diff_sessions(a, b)
        try:
            graph_a = build_graph(a).to_dict()
            graph_b = build_graph(b).to_dict()
        except Exception:  # noqa: BLE001
            graph_a = graph_b = None
    return templates.TemplateResponse(request, "diff.html", {
        "sessions": sessions,
        "a": a,
        "b": b,
        "diff": diff,
        "graph_a_json": json.dumps(graph_a or {}, default=str),
        "graph_b_json": json.dumps(graph_b or {}, default=str),
    })


@app.get("/config", response_class=HTMLResponse)
def config_page(request: Request):
    cfg = get_config()
    return templates.TemplateResponse(request, "config.html", {
        "config": cfg.to_dict(),
        "db_size": db.db_size_bytes(),
    })


# ---------- HTMX partial: step inspector ----------

@app.get("/_partials/step/{step_id}", response_class=HTMLResponse)
def step_inspector(request: Request, step_id: str):
    step = db.get_step(step_id)
    if not step:
        return HTMLResponse("<div class='empty'>Step not found.</div>", status_code=404)
    tools = db.list_tool_calls(step_id)
    snap = db.get_snapshot(step_id)
    return templates.TemplateResponse(request, "_step_inspector.html", {
        "step": step,
        "tool_calls": tools,
        "snapshot": snap,
    })


@app.get("/_partials/anomaly_feed", response_class=HTMLResponse)
def anomaly_feed(request: Request):
    items = db.list_anomalies(limit=50)
    return templates.TemplateResponse(request, "_anomaly_feed.html", {
        "anomalies": items,
    })


# ---------- JSON API ----------

@app.get("/api/sessions")
def api_sessions(limit: int = 200) -> JSONResponse:
    return JSONResponse([_session_dict(s) for s in db.list_sessions(limit=limit)])


@app.get("/api/sessions/{session_id}")
def api_session(session_id: str):
    s = db.get_session(session_id)
    if not s:
        raise HTTPException(404)
    steps = db.list_steps(session_id)
    return JSONResponse({
        "session": _session_dict(s),
        "steps": [_step_dict(st) for st in steps],
    })


@app.get("/api/sessions/{session_id}/graph")
def api_graph(session_id: str):
    s = db.get_session(session_id)
    if not s:
        raise HTTPException(404)
    return JSONResponse(build_graph(session_id).to_dict())


@app.get("/api/sessions/{session_id}/replay")
def api_replay(session_id: str):
    s = db.get_session(session_id)
    if not s:
        raise HTTPException(404)
    replay = Replay(session_id)
    return JSONResponse({
        "session_id": session_id,
        "steps": [
            {
                "index": rs.index,
                "step": _step_dict(rs.step),
                "diff": rs.diff.to_dict(),
                "snapshot": (rs.snapshot.state if rs.snapshot else None),
            }
            for rs in replay.steps_with_diffs()
        ],
    })


@app.get("/api/anomalies")
def api_anomalies(session_id: str | None = None) -> JSONResponse:
    return JSONResponse([_anomaly_dict(a) for a in db.list_anomalies(session_id)])


@app.get("/api/health", response_class=PlainTextResponse)
def api_health() -> str:
    return "ok"


# ---------- helpers ----------

def _session_dict(s) -> dict[str, Any]:
    return {
        "id": s.id,
        "name": s.name,
        "agent_type": s.agent_type,
        "started_at": s.started_at,
        "ended_at": s.ended_at,
        "total_cost_usd": s.total_cost_usd,
        "total_tokens": s.total_tokens,
        "step_count": s.step_count,
        "anomaly_count": s.anomaly_count,
    }


def _step_dict(s) -> dict[str, Any]:
    return {
        "id": s.id,
        "session_id": s.session_id,
        "parent_id": s.parent_id,
        "timestamp": s.timestamp,
        "function_name": s.function_name,
        "model": s.model,
        "provider": s.provider,
        "latency_ms": s.latency_ms,
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.completion_tokens,
        "total_tokens": s.total_tokens,
        "cost_usd": s.cost_usd,
        "error": s.error,
    }


def _anomaly_dict(a) -> dict[str, Any]:
    return {
        "id": a.id,
        "session_id": a.session_id,
        "step_id": a.step_id,
        "rule": a.rule,
        "severity": a.severity,
        "message": a.message,
        "fired_at": a.fired_at,
    }
