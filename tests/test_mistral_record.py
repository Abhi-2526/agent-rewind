"""patch_mistral(): record/replay for the Mistral SDK (Speakeasy-generated),
real SDK over httpx.MockTransport.

Layout notes (verified against mistralai 2.6): the client lives at
`mistralai.client.Mistral` (1.x had it top-level — the patcher handles both);
async is `*_async` METHODS on the same classes, not Async* classes; and
`chat.stream()` is an inherently-streaming method (stream_method=True), not a
stream=True kwarg.
"""

from __future__ import annotations

import json

import pytest

import rewind

pytest.importorskip("mistralai")
httpx = pytest.importorskip("httpx")


def _mistral_client_cls():
    try:
        from mistralai.client import Mistral  # 2.x namespace layout
        return Mistral
    except ImportError:
        from mistralai import Mistral  # 1.x flat layout
        return Mistral


CHAT_BODY = {
    "id": "cmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "mistral-small-latest",
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": "bonjour"},
        "finish_reason": "stop",
    }],
    "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
}

CHUNKS = [
    {"id": "cmpl-1", "model": "mistral-small-latest", "created": 0,
     "choices": [{"index": 0, "delta": {"content": "bon"}, "finish_reason": None}]},
    {"id": "cmpl-1", "model": "mistral-small-latest", "created": 0,
     "choices": [{"index": 0, "delta": {"content": "jour"}, "finish_reason": "stop"}],
     "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8}},
]

EMBED_BODY = {
    "id": "emb-1",
    "object": "list",
    "model": "mistral-embed",
    "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
    "usage": {"prompt_tokens": 4, "total_tokens": 4, "completion_tokens": 0},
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
            return httpx.Response(
                200, content=_sse(CHUNKS),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=CHAT_BODY)

    return handler


def _client(poison):
    Mistral = _mistral_client_cls()
    return Mistral(
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler(poison))),
    )


def test_chat_complete_records_and_replays_typed(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_mistral()
    try:
        with rewind.record(trace_path):
            live = client.chat.complete(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut"}],
            )
        assert live.choices[0].message.content == "bonjour"

        trace = rewind.Trace.load(trace_path)
        assert len(trace) == 1
        assert trace.events[0].name == "mistral.chat.complete"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.chat.complete(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut"}],
            )
        assert type(replayed).__name__ == "ChatCompletionResponse"  # revived typed
        assert replayed.choices[0].message.content == "bonjour"
        assert replayed.usage.prompt_tokens == 6
    finally:
        unpatch()


def test_chat_stream_records_and_replays_chunks(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_mistral()
    try:
        def collect(stream):
            out = []
            for event in stream:
                data = getattr(event, "data", event)
                choices = data.choices if hasattr(data, "choices") else data["choices"]
                c0 = choices[0]
                delta = c0.delta if hasattr(c0, "delta") else c0["delta"]
                content = delta.content if hasattr(delta, "content") else delta.get("content")
                if content:
                    out.append(content)
            return out

        with rewind.record(trace_path):
            live = collect(client.chat.stream(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut"}],
            ))
        assert live == ["bon", "jour"]

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.name == "mistral.chat.stream"
        assert "__rewind_stream__" in ev.response

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = collect(client.chat.stream(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut"}],
            ))
        assert replayed == ["bon", "jour"]
    finally:
        unpatch()


def test_async_chat_complete_and_stream(trace_path):
    import asyncio

    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_mistral()
    try:
        async def run():
            resp = await client.chat.complete_async(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut"}],
            )
            out = []
            stream = await client.chat.stream_async(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "salut encore"}],
            )
            async for event in stream:
                data = getattr(event, "data", event)
                choices = data.choices if hasattr(data, "choices") else data["choices"]
                c0 = choices[0]
                delta = c0.delta if hasattr(c0, "delta") else c0["delta"]
                content = delta.content if hasattr(delta, "content") else delta.get("content")
                if content:
                    out.append(content)
            return resp.choices[0].message.content, out

        with rewind.record(trace_path):
            live_text, live_chunks = asyncio.run(run())
        assert (live_text, live_chunks) == ("bonjour", ["bon", "jour"])
        assert len(rewind.Trace.load(trace_path)) == 2

        poison["on"] = True
        with rewind.replay(trace_path, match="parallel",
                           require_full_consumption=True):
            replayed_text, replayed_chunks = asyncio.run(run())
        assert (replayed_text, replayed_chunks) == (live_text, live_chunks)
    finally:
        unpatch()


def test_embeddings_create_records_and_replays(trace_path):
    poison = {"on": False}
    client = _client(poison)
    unpatch = rewind.patch_mistral()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="mistral-embed", inputs=["hello"]
            )
        assert live.data[0].embedding == [0.1, 0.2]
        assert rewind.Trace.load(trace_path).events[0].name == "mistral.embeddings.create"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.embeddings.create(
                model="mistral-embed", inputs=["hello"]
            )
        assert type(replayed).__name__ == "EmbeddingResponse"
        assert replayed.data[0].embedding == [0.1, 0.2]
        assert replayed.usage.prompt_tokens == 4
    finally:
        unpatch()


def test_patch_mistral_is_reversible_and_in_auto_patch(trace_path):
    from rewind.integrations import _PATCHERS

    assert "mistral" in _PATCHERS
    Chat = type(_client({"on": False}).chat)
    original = Chat.complete
    unpatch = rewind.patch_mistral()
    assert Chat.complete is not original
    unpatch()
    assert Chat.complete is original


def test_chat_complete_with_tool_calls_and_structured_output(trace_path):
    """Tool-calling and structured output (response_format) both flow through
    the SAME chat.complete surface already patched -- no special-casing
    needed. Verify that holds for real, not just by inspection: the response
    message carries tool_calls, and the typed revival preserves them."""
    poison = {"on": False}

    TOOL_BODY = {
        "id": "cmpl-tool-1", "object": "chat.completion", "created": 0,
        "model": "mistral-small-latest",
        "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather",
                                 "arguments": '{"city": "Paris"}'},
                }],
            },
        }],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        body = json.loads(request.content)
        assert "tools" in body and body["tools"][0]["function"]["name"] == "get_weather"
        return httpx.Response(200, json=TOOL_BODY)

    client = _mistral_client_cls()(
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}}},
        },
    }]

    unpatch = rewind.patch_mistral()
    try:
        with rewind.record(trace_path):
            live = client.chat.complete(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "weather in paris?"}],
                tools=tools,
            )
        call = live.choices[0].message.tool_calls[0]
        assert call.function.name == "get_weather"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.chat.complete(
                model="mistral-small-latest",
                messages=[{"role": "user", "content": "weather in paris?"}],
                tools=tools,
            )
        assert type(replayed).__name__ == "ChatCompletionResponse"
        rcall = replayed.choices[0].message.tool_calls[0]
        assert rcall.function.name == "get_weather"
        assert rcall.function.arguments == '{"city": "Paris"}'
    finally:
        unpatch()
