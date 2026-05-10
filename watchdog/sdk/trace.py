"""Tracing primitives: ``@trace`` decorator + ``session`` context manager.

Captures function calls as ``Step`` rows and groups them under
``Session`` rows. Nested calls become child steps via ``ContextVar``s
that hold the active session and step IDs.

Errors raised inside instrumented code propagate to the caller; the SDK
catches its own internal errors so the host agent never crashes because
of tracing.
"""

from __future__ import annotations

import functools
import inspect
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, TypeVar

from watchdog.config import get_config
from watchdog.pricing import estimate_cost
from watchdog.sdk.capture import CapturedCall, hash_prompt
from watchdog.storage import db
from watchdog.storage.models import Anomaly, Session, Snapshot, Step

F = TypeVar("F", bound=Callable[..., Any])

_current_session_id: ContextVar[str | None] = ContextVar("watchdog_session_id", default=None)
_current_step_id: ContextVar[str | None] = ContextVar("watchdog_step_id", default=None)


def current_session_id() -> str | None:
    return _current_session_id.get()


def current_step_id() -> str | None:
    return _current_step_id.get()


def _new_id() -> str:
    return str(uuid.uuid4())


def _safe_repr(value: Any, max_len: int = 1000) -> str:
    try:
        s = repr(value)
    except Exception:  # noqa: BLE001
        s = f"<unrepr-able {type(value).__name__}>"
    if len(s) > max_len:
        s = s[:max_len] + "...(truncated)"
    return s


def _function_signature_args(func: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return {k: _safe_repr(v) for k, v in bound.arguments.items()}
    except (TypeError, ValueError):
        return {"args": _safe_repr(args), "kwargs": _safe_repr(kwargs)}


def _start_session(
    name: str | None,
    agent_type: str | None,
    metadata: dict[str, Any] | None,
) -> str:
    sid = _new_id()
    db.insert_session(Session(
        id=sid,
        name=name,
        agent_type=agent_type,
        started_at=db.now_iso(),
        metadata=metadata or {},
    ))
    return sid


def _end_session(session_id: str) -> None:
    try:
        db.update_session_end(session_id, db.now_iso())
    except Exception:  # noqa: BLE001
        pass


# ---------- public step recorder (used by autopatch) ----------

def record_step(
    *,
    function_name: str | None = None,
    captured: CapturedCall | None = None,
    latency_ms: float = 0.0,
    error: str | None = None,
    extra: dict[str, Any] | None = None,
    snapshot_state: Any | None = None,
    parent_id: str | None = None,
    session_id: str | None = None,
) -> Step | None:
    """Persist a step. Used by autopatch and other instrumentation.

    Returns the inserted Step, or ``None`` if persistence failed.
    """
    try:
        sid = session_id or _current_session_id.get()
        owner = False
        if sid is None:
            sid = _start_session(name="implicit", agent_type=None, metadata=None)
            _current_session_id.set(sid)
            owner = True

        pid = parent_id if parent_id is not None else _current_step_id.get()

        cfg = get_config()

        prompt = None
        response = None
        model = None
        provider = None
        p_tokens = c_tokens = t_tokens = 0
        cost = 0.0
        p_hash = ""
        tool_calls_data: list[dict[str, Any]] = []

        if captured is not None:
            if cfg.capture_prompt:
                prompt = captured.prompt
                response = captured.response
            else:
                prompt = [{"role": m.get("role", "?"), "content": "[redacted]"}
                          for m in captured.prompt]
                response = {"redacted": True, "model": captured.model}
            model = captured.model
            provider = captured.provider
            p_tokens = captured.prompt_tokens
            c_tokens = captured.completion_tokens
            t_tokens = captured.total_tokens or (p_tokens + c_tokens)
            if model:
                cost = estimate_cost(model, p_tokens, c_tokens)
            p_hash = hash_prompt(captured.prompt)
            tool_calls_data = captured.tool_calls

        step = Step(
            id=_new_id(),
            session_id=sid,
            parent_id=pid,
            timestamp=db.now_iso(),
            function_name=function_name,
            model=model,
            provider=provider,
            prompt=prompt,
            response=response,
            prompt_hash=p_hash,
            latency_ms=latency_ms,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=t_tokens,
            cost_usd=cost,
            error=error,
            extra=extra or {},
        )
        db.insert_step(step)

        for tc in tool_calls_data:
            from watchdog.storage.models import ToolCall

            db.insert_tool_call(ToolCall(
                id=_new_id(),
                step_id=step.id,
                tool_name=tc.get("name") or "<unknown>",
                arguments=tc.get("input") or {},
                result=None,
            ))

        if snapshot_state is not None:
            try:
                import json as _json
                state_json = _json.dumps(snapshot_state, default=str, ensure_ascii=False)
            except (TypeError, ValueError):
                state_json = "{}"
            db.insert_snapshot(Snapshot(id=_new_id(), step_id=step.id, state_json=state_json))

        # Evaluate anomalies *before* bumping session totals so rules that
        # compare 'total before this step' vs 'total after this step' have
        # a clean reference point.
        _evaluate_anomalies(step, sid)
        db.bump_session_totals(sid, cost_usd=cost, tokens=t_tokens)

        if owner:
            _end_session(sid)
        return step
    except Exception:  # noqa: BLE001
        return None


def _evaluate_anomalies(step: Step, session_id: str) -> None:
    try:
        from watchdog.analysis.anomaly import evaluate_step

        anomalies = evaluate_step(step)
        for a in anomalies:
            db.insert_anomaly(a)
        if anomalies:
            db.bump_session_totals(session_id, cost_usd=0.0, tokens=0,
                                   anomalies_added=len(anomalies),
                                   steps_added=0)
    except Exception:  # noqa: BLE001
        pass


# ---------- @trace decorator ----------

def trace(
    func: F | None = None,
    *,
    name: str | None = None,
    agent_type: str | None = None,
    capture_args: bool = True,
) -> Any:
    """Decorate any function to capture it as a session/step.

    Usage::

        @trace
        def my_agent(task: str): ...

        @trace(name="planner", agent_type="research")
        def planner(...): ...
    """

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            existing_session = _current_session_id.get()
            owner = existing_session is None
            sid = existing_session or _start_session(
                name=name or fn.__name__,
                agent_type=agent_type,
                metadata={"function": fn.__qualname__},
            )

            tok_session = _current_session_id.set(sid)

            parent_step = _current_step_id.get()
            step_id = _new_id()
            tok_step = _current_step_id.set(step_id)

            args_snapshot = _function_signature_args(fn, args, kwargs) if capture_args else {}

            start = time.perf_counter()
            error: str | None = None
            result_repr: str | None = None
            ret: Any = None
            try:
                ret = fn(*args, **kwargs)
                result_repr = _safe_repr(ret)
                return ret
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                raise
            finally:
                latency_ms = (time.perf_counter() - start) * 1000.0
                try:
                    step = Step(
                        id=step_id,
                        session_id=sid,
                        parent_id=parent_step,
                        timestamp=db.now_iso(),
                        function_name=fn.__qualname__,
                        model=None,
                        provider=None,
                        prompt=None,
                        response=None,
                        prompt_hash="",
                        latency_ms=latency_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        cost_usd=0.0,
                        error=error,
                        extra={"args": args_snapshot, "result": result_repr},
                    )
                    db.insert_step(step)
                    _evaluate_anomalies(step, sid)
                    db.bump_session_totals(sid, cost_usd=0.0, tokens=0)
                except Exception:  # noqa: BLE001
                    pass

                _current_step_id.reset(tok_step)
                _current_session_id.reset(tok_session)
                if owner:
                    _end_session(sid)

        return wrapper  # type: ignore[return-value]

    if func is None:
        return decorator
    return decorator(func)


# ---------- session context manager ----------

@contextmanager
def session(
    name: str | None = None,
    agent_type: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Define an explicit session boundary.

    Usage::

        with watchdog.session("my-agent-run", agent_type="research") as sid:
            run_my_agent()
    """
    existing = _current_session_id.get()
    owner = existing is None
    sid = existing or _start_session(name=name, agent_type=agent_type, metadata=metadata)
    tok_session = _current_session_id.set(sid)
    try:
        yield sid
    finally:
        _current_session_id.reset(tok_session)
        if owner:
            _end_session(sid)
