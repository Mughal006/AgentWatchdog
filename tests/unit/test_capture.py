"""Tests for the field-extraction layer."""

from __future__ import annotations

from watchdog.sdk.capture import (
    capture_anthropic,
    capture_openai,
    hash_prompt,
    normalise_messages,
)


def test_capture_anthropic_basic():
    response = {
        "id": "msg_1",
        "model": "claude-3-5-sonnet-20241022",
        "content": [{"type": "text", "text": "Hello!"}],
        "usage": {"input_tokens": 12, "output_tokens": 4},
    }
    cc = capture_anthropic(
        messages=[{"role": "user", "content": "hi"}],
        response=response,
    )
    assert cc.provider == "anthropic"
    assert cc.model == "claude-3-5-sonnet-20241022"
    assert cc.text == "Hello!"
    assert cc.prompt_tokens == 12
    assert cc.completion_tokens == 4
    assert cc.total_tokens == 16


def test_capture_anthropic_tool_use():
    response = {
        "model": "claude-3-5-sonnet-20241022",
        "content": [
            {"type": "text", "text": "Calling tool..."},
            {"type": "tool_use", "id": "tu1", "name": "web_search",
             "input": {"q": "watchdog"}},
        ],
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    cc = capture_anthropic([], response)
    assert len(cc.tool_calls) == 1
    assert cc.tool_calls[0]["name"] == "web_search"
    assert cc.tool_calls[0]["input"] == {"q": "watchdog"}


def test_capture_openai_basic():
    response = {
        "model": "gpt-4o-mini",
        "choices": [{
            "message": {"role": "assistant", "content": "world"},
        }],
        "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
    }
    cc = capture_openai([{"role": "user", "content": "hi"}], response)
    assert cc.provider == "openai"
    assert cc.model == "gpt-4o-mini"
    assert cc.text == "world"
    assert cc.total_tokens == 10


def test_capture_openai_tool_calls():
    response = {
        "model": "gpt-4o",
        "choices": [{"message": {
            "content": None,
            "tool_calls": [{
                "id": "tc1",
                "function": {"name": "lookup", "arguments": '{"q": "x"}'},
            }],
        }}],
    }
    cc = capture_openai([], response)
    assert len(cc.tool_calls) == 1
    assert cc.tool_calls[0]["name"] == "lookup"
    assert cc.tool_calls[0]["input"] == {"q": "x"}


def test_normalise_messages_handles_objects():
    class M:
        def __init__(self, role, content):
            self.role = role
            self.content = content

    msgs = [M("user", "hi"), M("assistant", "ok")]
    out = normalise_messages(msgs)
    assert len(out) == 2
    assert out[0]["role"] == "user"


def test_hash_prompt_is_stable():
    p = [{"role": "user", "content": "hello"}]
    h1 = hash_prompt(p)
    h2 = hash_prompt([{"role": "user", "content": "hello"}])
    assert h1 == h2
    h3 = hash_prompt([{"role": "user", "content": "hello world"}])
    assert h1 != h3
