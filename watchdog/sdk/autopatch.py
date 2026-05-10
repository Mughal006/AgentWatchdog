"""Auto-patch the Anthropic and OpenAI Python clients.

When ``watchdog.autopatch()`` is called, the SDKs' top-level "create"
methods are wrapped so that every LLM call produces a step record. This
is opt-in. Calling ``unpatch()`` restores the originals.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Callable

from watchdog.sdk.capture import capture_anthropic, capture_openai
from watchdog.sdk.trace import record_step

log = logging.getLogger("watchdog.autopatch")

_PATCHES: list[tuple[Any, str, Callable[..., Any]]] = []


def _wrap_anthropic_messages_create(original: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        error: str | None = None
        response = None
        try:
            response = original(self, *args, **kwargs)
            return response
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            try:
                latency_ms = (time.perf_counter() - start) * 1000.0
                captured = capture_anthropic(
                    messages=kwargs.get("messages") or (args[0] if args else []),
                    response=response,
                    model_arg=kwargs.get("model"),
                )
                record_step(
                    function_name="anthropic.messages.create",
                    captured=captured,
                    latency_ms=latency_ms,
                    error=error,
                )
            except Exception:  # noqa: BLE001
                pass

    return wrapped


def _wrap_openai_chat_create(original: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        error: str | None = None
        response = None
        try:
            response = original(self, *args, **kwargs)
            return response
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            try:
                latency_ms = (time.perf_counter() - start) * 1000.0
                captured = capture_openai(
                    messages=kwargs.get("messages"),
                    response=response,
                    model_arg=kwargs.get("model"),
                )
                record_step(
                    function_name="openai.chat.completions.create",
                    captured=captured,
                    latency_ms=latency_ms,
                    error=error,
                )
            except Exception:  # noqa: BLE001
                pass

    return wrapped


def _try_patch_anthropic() -> bool:
    try:
        module = importlib.import_module("anthropic.resources.messages")
    except ImportError:
        return False
    target_cls = getattr(module, "Messages", None)
    if target_cls is None:
        return False
    original = target_cls.create
    target_cls.create = _wrap_anthropic_messages_create(original)
    _PATCHES.append((target_cls, "create", original))
    log.info("Patched anthropic.resources.messages.Messages.create")
    return True


def _try_patch_openai() -> bool:
    try:
        module = importlib.import_module("openai.resources.chat.completions")
    except ImportError:
        return False
    target_cls = getattr(module, "Completions", None)
    if target_cls is None:
        return False
    original = target_cls.create
    target_cls.create = _wrap_openai_chat_create(original)
    _PATCHES.append((target_cls, "create", original))
    log.info("Patched openai.resources.chat.completions.Completions.create")
    return True


def autopatch() -> dict[str, bool]:
    """Patch the supported LLM clients in-process.

    Returns a dict reporting which providers were successfully patched.
    Safe to call repeatedly — already-patched targets are not re-patched.
    """
    if _PATCHES:
        return {"anthropic": True, "openai": True}
    return {
        "anthropic": _try_patch_anthropic(),
        "openai": _try_patch_openai(),
    }


def unpatch() -> None:
    """Restore originals for every patched target."""
    while _PATCHES:
        cls, attr, original = _PATCHES.pop()
        try:
            setattr(cls, attr, original)
        except Exception:  # noqa: BLE001
            pass
