"""patch_fireworks(): record/replay for the Fireworks AI SDK, real SDK over
httpx.MockTransport.

Another Stainless clone (same family as Groq/Together), but with real
differences confirmed by inspection, not assumed from Groq/Together's shape:
there is no embeddings resource module at all (chat-only coverage), and a
sharp naming trap -- `fireworks.types` exports a top-level
`CompletionCreateResponse` for the *legacy* `/v1/completions` endpoint
(`Choice.text`, no `message`), while the real chat response of the same
short name lives under `fireworks.types.chat` (`Choice.message`). Confirmed
by reproducing a live call and inspecting what `cast_to` the SDK actually
uses, not by matching top-level field names alone.
"""

from __future__ import annotations

import json

import pytest

import rewind

fireworks = pytest.importorskip("fireworks")
httpx = pytest.importorskip("httpx")

CHAT_BODY = {
    "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
    "model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hello from fireworks"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
}

CHUNKS = [
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
     "choices": [{"index": 0, "delta": {"content": "fire"}, "finish_reason": None}]},
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
     "choices": [{"index": 0, "delta": {"content": "works!"}, "finish_reason": "stop"}]},
]


def _sse(chunks) -> bytes:
    out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    out += "data: [DONE]\n\n"
    return out.encode()


def _handler(poison):
    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, content=_sse(CHUNKS),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=CHAT_BODY)

    return handler


def _client(poison):
    return fireworks.Fireworks(
        api_key="fw-test",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
    )


def test_chat_completions_create_records_and_replays_typed(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_fireworks()
    try:
        with rewind.record(trace_path):
            live = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert live.choices[0].message.content == "hello from fireworks"
        assert rewind.Trace.load(trace_path).events[0].name == "fireworks.chat.completions.create"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert type(replayed).__name__ == "CompletionCreateResponse"
        assert replayed.choices[0].message.content == "hello from fireworks"
        assert replayed.usage.prompt_tokens == 5
    finally:
        unpatch()


def test_chat_completions_stream_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_fireworks()
    try:
        with rewind.record(trace_path):
            live = [c.choices[0].delta.content
                    for c in client.chat.completions.create(
                        model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                        messages=[{"role": "user", "content": "hi"}], stream=True,
                    ) if c.choices[0].delta.content]
        assert live == ["fire", "works!"]

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = [c.choices[0].delta.content
                        for c in client.chat.completions.create(
                            model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                            messages=[{"role": "user", "content": "hi"}], stream=True,
                        ) if c.choices[0].delta.content]
        assert replayed == ["fire", "works!"]
    finally:
        unpatch()


def test_with_raw_response_path(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_fireworks()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            raw = client.chat.completions.with_raw_response.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": "hi"}],
            )
        live = raw.parse()
        assert live.choices[0].message.content == "hello from fireworks"

        poison["on"] = True
        with rewind.replay(trace_path):
            shim = client.chat.completions.with_raw_response.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": "hi"}],
            )
        replayed = shim.parse()
        assert replayed.choices[0].message.content == "hello from fireworks"
    finally:
        unpatch()


def test_no_embeddings_surface_is_a_silent_noop_not_a_crash(trace_path):
    """Fireworks ships no embeddings resource module at all -- patch_fireworks()
    must simply skip it (an expected old/absent-feature case, not a gap= drift
    warning), not raise."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", rewind.PatchGapWarning)
        unpatch = rewind.patch_fireworks()  # must not warn or raise
    unpatch()


def test_patch_fireworks_is_reversible_and_registered():
    from rewind.integrations import _PATCHERS

    assert "fireworks" in _PATCHERS
    unpatch = rewind.patch_fireworks()
    Completions = fireworks.resources.chat.completions.CompletionsResource
    assert getattr(Completions.create, "__rewind_patched__", False)
    unpatch()
    assert not getattr(Completions.create, "__rewind_patched__", False)
