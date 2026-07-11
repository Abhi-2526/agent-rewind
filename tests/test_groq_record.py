"""patch_groq(): record/replay for the Groq SDK, real SDK over
httpx.MockTransport.

Groq is a Stainless-generated clone of the openai SDK's own architecture
(verified against groq 1.5): `Completions`/`AsyncCompletions`,
`Embeddings`/`AsyncEmbeddings`, `with_raw_response`, `groq._models.
construct_type(type_=, value=)` -- the same signature `_construct_openai`
already drives. Revival goes through a shared `_construct_stainless` helper
parameterized by module name, not a copy of `_construct_openai`.
"""

from __future__ import annotations

import json

import pytest

import rewind

groq = pytest.importorskip("groq")
httpx = pytest.importorskip("httpx")

CHAT_BODY = {
    "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
    "model": "llama-3.3-70b-versatile",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hello from groq"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
}

CHUNKS = [
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "llama-3.3-70b-versatile",
     "choices": [{"index": 0, "delta": {"content": "gro"}, "finish_reason": None}]},
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "llama-3.3-70b-versatile",
     "choices": [{"index": 0, "delta": {"content": "q!"}, "finish_reason": "stop"}]},
]

EMBED_BODY = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "nomic-embed-text-v1_5",
    "usage": {"prompt_tokens": 4, "total_tokens": 4},
}


def _sse(chunks) -> bytes:
    out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    out += "data: [DONE]\n\n"
    return out.encode()


def _handler(poison):
    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        path = request.url.path
        if path.endswith("/embeddings"):
            return httpx.Response(200, json=EMBED_BODY)
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, content=_sse(CHUNKS),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=CHAT_BODY)

    return handler


def _client(poison):
    return groq.Groq(
        api_key="gsk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
    )


def _async_client(poison):
    return groq.AsyncGroq(
        api_key="gsk-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler(poison))),
    )


def test_chat_completions_create_records_and_replays_typed(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_groq()
    try:
        with rewind.record(trace_path):
            live = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert live.choices[0].message.content == "hello from groq"
        assert rewind.Trace.load(trace_path).events[0].name == "groq.chat.completions.create"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert type(replayed).__name__ == "ChatCompletion"
        assert replayed.choices[0].message.content == "hello from groq"
        assert replayed.usage.prompt_tokens == 5
    finally:
        unpatch()


def test_chat_completions_stream_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_groq()
    try:
        with rewind.record(trace_path):
            live = [c.choices[0].delta.content
                    for c in client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role": "user", "content": "hi"}], stream=True,
                    ) if c.choices[0].delta.content]
        assert live == ["gro", "q!"]

        ev = rewind.Trace.load(trace_path).events[0]
        assert "__rewind_stream__" in ev.response

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = [c.choices[0].delta.content
                        for c in client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[{"role": "user", "content": "hi"}], stream=True,
                        ) if c.choices[0].delta.content]
        assert replayed == ["gro", "q!"]
    finally:
        unpatch()


def test_async_chat_completions(trace_path):
    import asyncio

    poison = {"on": False}
    client = _async_client(poison)
    unpatch = rewind.patch_groq()
    try:
        with rewind.record(trace_path):
            live = asyncio.run(client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            ))
        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = asyncio.run(client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            ))
        assert replayed.choices[0].message.content == live.choices[0].message.content
    finally:
        unpatch()


def test_embeddings_create_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_groq()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="nomic-embed-text-v1_5", input="hello",
            )
        assert live.data[0].embedding == [0.1, 0.2, 0.3]
        assert rewind.Trace.load(trace_path).events[0].name == "groq.embeddings.create"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.embeddings.create(
                model="nomic-embed-text-v1_5", input="hello",
            )
        assert type(replayed).__name__ == "CreateEmbeddingResponse"
        assert replayed.data[0].embedding == [0.1, 0.2, 0.3]
    finally:
        unpatch()


def test_with_raw_response_path(trace_path):
    """with_raw_response wrappers capture `completions.create` ONCE, at
    construction (`self.create = to_raw_response_wrapper(completions.create)`)
    -- like Cohere's chat/chat_stream, this must be constructed AFTER
    patching or the wrapper binds to the pre-patch original."""
    poison = {"on": False}
    unpatch = rewind.patch_groq()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            raw = client.chat.completions.with_raw_response.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            )
        live = raw.parse()
        assert live.choices[0].message.content == "hello from groq"

        poison["on"] = True
        with rewind.replay(trace_path):
            shim = client.chat.completions.with_raw_response.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": "hi"}],
            )
        replayed = shim.parse()
        assert replayed.choices[0].message.content == "hello from groq"
    finally:
        unpatch()


def test_patch_groq_is_reversible_and_registered():
    from rewind.integrations import _PATCHERS

    assert "groq" in _PATCHERS
    original = groq.Groq.__init__  # class attr untouched by patch; sanity anchor
    unpatch = rewind.patch_groq()
    Completions = groq.resources.chat.completions.Completions
    assert getattr(Completions.create, "__rewind_patched__", False)
    unpatch()
    assert not getattr(Completions.create, "__rewind_patched__", False)
    assert groq.Groq.__init__ is original
