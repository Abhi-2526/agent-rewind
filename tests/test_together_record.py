"""patch_together(): record/replay for the Together AI SDK, real SDK over
httpx.MockTransport.

Together is a Stainless clone like Groq, but its own codegen config suffixes
every resource class with "Resource" (`CompletionsResource`, not
`Completions`) and names the embeddings response type `Embedding`, not
`CreateEmbeddingResponse` -- verified by inspection, not assumed from Groq's
shape.
"""

from __future__ import annotations

import json

import pytest

import rewind

together = pytest.importorskip("together")
httpx = pytest.importorskip("httpx")

CHAT_BODY = {
    "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
    "model": "meta-llama/Llama-3.3-70B",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hello from together"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
}

CHUNKS = [
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "meta-llama/Llama-3.3-70B",
     "choices": [{"index": 0, "delta": {"content": "to"}, "finish_reason": None}]},
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
     "model": "meta-llama/Llama-3.3-70B",
     "choices": [{"index": 0, "delta": {"content": "gether!"}, "finish_reason": "stop"}]},
]

EMBED_BODY = {
    "object": "list", "model": "togethercomputer/m2-bert-80M-8k-retrieval",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.4, 0.5, 0.6]}],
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
    return together.Together(
        api_key="tg-test",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
    )


def test_chat_completions_create_records_and_replays_typed(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_together()
    try:
        with rewind.record(trace_path):
            live = client.chat.completions.create(
                model="meta-llama/Llama-3.3-70B",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert live.choices[0].message.content == "hello from together"
        assert rewind.Trace.load(trace_path).events[0].name == "together.chat.completions.create"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.chat.completions.create(
                model="meta-llama/Llama-3.3-70B",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert type(replayed).__name__ == "ChatCompletion"
        assert replayed.choices[0].message.content == "hello from together"
        assert replayed.usage.prompt_tokens == 5
    finally:
        unpatch()


def test_chat_completions_stream_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_together()
    try:
        with rewind.record(trace_path):
            live = [c.choices[0].delta.content
                    for c in client.chat.completions.create(
                        model="meta-llama/Llama-3.3-70B",
                        messages=[{"role": "user", "content": "hi"}], stream=True,
                    ) if c.choices[0].delta.content]
        assert live == ["to", "gether!"]

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = [c.choices[0].delta.content
                        for c in client.chat.completions.create(
                            model="meta-llama/Llama-3.3-70B",
                            messages=[{"role": "user", "content": "hi"}], stream=True,
                        ) if c.choices[0].delta.content]
        assert replayed == ["to", "gether!"]
    finally:
        unpatch()


def test_embeddings_create_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_together()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="togethercomputer/m2-bert-80M-8k-retrieval", input="hello",
            )
        assert live.data[0].embedding == [0.4, 0.5, 0.6]
        assert rewind.Trace.load(trace_path).events[0].name == "together.embeddings.create"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.embeddings.create(
                model="togethercomputer/m2-bert-80M-8k-retrieval", input="hello",
            )
        assert replayed.data[0].embedding == [0.4, 0.5, 0.6]
        assert not isinstance(replayed, dict)
    finally:
        unpatch()


def test_with_raw_response_path(trace_path):
    """Together stamps X-Stainless-Raw-Response: "raw" (not openai's "true")
    -- the same shared-helper fix Groq needed, exercised for a second SDK."""
    poison = {"on": False}
    unpatch = rewind.patch_together()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            raw = client.chat.completions.with_raw_response.create(
                model="meta-llama/Llama-3.3-70B",
                messages=[{"role": "user", "content": "hi"}],
            )
        live = raw.parse()
        assert live.choices[0].message.content == "hello from together"

        poison["on"] = True
        with rewind.replay(trace_path):
            shim = client.chat.completions.with_raw_response.create(
                model="meta-llama/Llama-3.3-70B",
                messages=[{"role": "user", "content": "hi"}],
            )
        replayed = shim.parse()
        assert replayed.choices[0].message.content == "hello from together"
    finally:
        unpatch()


def test_patch_together_is_reversible_and_registered():
    from rewind.integrations import _PATCHERS

    assert "together" in _PATCHERS
    unpatch = rewind.patch_together()
    Completions = together.resources.chat.completions.CompletionsResource
    assert getattr(Completions.create, "__rewind_patched__", False)
    unpatch()
    assert not getattr(Completions.create, "__rewind_patched__", False)
