"""patch_cohere(): record/replay for the Cohere v2 SDK (Fern-generated),
real SDK over httpx.MockTransport.

Layout (verified against cohere 7.0): chat/chat_stream/embed/rerank live on
the V2Client class (AsyncClientV2 for async); `chat_stream` is an
inherently-streaming method — and the ASYNC one is an async-generator
function, so callers write `async for e in client.chat_stream(...)` with no
await; the patch must preserve that calling convention.
"""

from __future__ import annotations

import json

import pytest

import rewind

cohere = pytest.importorskip("cohere")
httpx = pytest.importorskip("httpx")

CHAT_BODY = {
    "id": "chat-1",
    "message": {
        "role": "assistant",
        "content": [{"type": "text", "text": "cohere says hi"}],
    },
    "finish_reason": "COMPLETE",
    "usage": {
        "billed_units": {"input_tokens": 5, "output_tokens": 3},
        "tokens": {"input_tokens": 71, "output_tokens": 3},
    },
}

STREAM_EVENTS = [
    {"type": "message-start", "id": "chat-1",
     "delta": {"message": {"role": "assistant", "content": []}}},
    {"type": "content-start", "index": 0,
     "delta": {"message": {"content": {"type": "text", "text": ""}}}},
    {"type": "content-delta", "index": 0,
     "delta": {"message": {"content": {"text": "co"}}}},
    {"type": "content-delta", "index": 0,
     "delta": {"message": {"content": {"text": "here"}}}},
    {"type": "content-end", "index": 0},
    {"type": "message-end",
     "delta": {"finish_reason": "COMPLETE",
               "usage": {"billed_units": {"input_tokens": 5, "output_tokens": 2}}}},
]

EMBED_BODY = {
    "id": "emb-1",
    "embeddings": {"float": [[0.25, -0.5, 0.75]]},
    "texts": ["hello"],
    "meta": {"billed_units": {"input_tokens": 3}},
}

RERANK_BODY = {
    "id": "rr-1",
    "results": [
        {"index": 1, "relevance_score": 0.98},
        {"index": 0, "relevance_score": 0.12},
    ],
    "meta": {"billed_units": {"search_units": 1}},
}


def _sse(events) -> bytes:
    out = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return out.encode()


def _handler(poison):
    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        path = request.url.path
        if path.endswith("/embed"):
            return httpx.Response(200, json=EMBED_BODY)
        if path.endswith("/rerank"):
            return httpx.Response(200, json=RERANK_BODY)
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(
                200, content=_sse(STREAM_EVENTS),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=CHAT_BODY)

    return handler


def _client(poison):
    return cohere.ClientV2(
        api_key="ck-test",
        httpx_client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
    )


def _async_client(poison):
    return cohere.AsyncClientV2(
        api_key="ck-test",
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler(poison))),
    )


def _delta_text(event) -> str | None:
    etype = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)
    if etype != "content-delta":
        return None
    node = event
    for key in ("delta", "message", "content", "text"):
        node = getattr(node, key, None) if not isinstance(node, dict) else node.get(key)
        if node is None:
            return None
    return node if isinstance(node, str) else None


def test_chat_records_and_replays_typed(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    client = _client(poison)  # constructed AFTER patching (see patch_cohere)
    try:
        with rewind.record(trace_path):
            live = client.chat(
                model="command-r", messages=[{"role": "user", "content": "hi"}]
            )
        assert live.message.content[0].text == "cohere says hi"
        assert rewind.Trace.load(trace_path).events[0].name == "cohere.chat"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.chat(
                model="command-r", messages=[{"role": "user", "content": "hi"}]
            )
        assert not isinstance(replayed, dict), "must revive the typed response"
        assert replayed.message.content[0].text == "cohere says hi"
        assert replayed.usage.billed_units.input_tokens == 5
    finally:
        unpatch()


def test_chat_stream_records_and_replays(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    client = _client(poison)  # constructed AFTER patching (see patch_cohere)
    try:
        with rewind.record(trace_path):
            live = [t for e in client.chat_stream(
                model="command-r", messages=[{"role": "user", "content": "hi"}]
            ) if (t := _delta_text(e))]
        assert live == ["co", "here"]

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.name == "cohere.chat_stream"
        assert "__rewind_stream__" in ev.response

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = [t for e in client.chat_stream(
                model="command-r", messages=[{"role": "user", "content": "hi"}]
            ) if (t := _delta_text(e))]
        assert replayed == ["co", "here"]
    finally:
        unpatch()


def test_async_chat_stream_preserves_async_for_convention(trace_path):
    """AsyncClientV2.chat_stream is an ASYNC GENERATOR: `async for ... in
    client.chat_stream(...)` with no await. The patched method must keep that
    exact convention on record AND replay."""
    import asyncio

    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    client = _async_client(poison)  # constructed AFTER patching
    try:
        async def run():
            out = []
            async for e in client.chat_stream(
                model="command-r", messages=[{"role": "user", "content": "hi"}]
            ):
                t = _delta_text(e)
                if t:
                    out.append(t)
            return out

        with rewind.record(trace_path):
            live = asyncio.run(run())
        assert live == ["co", "here"]

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = asyncio.run(run())
        assert replayed == ["co", "here"]
    finally:
        unpatch()


def test_embed_and_rerank_record_and_replay(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    client = _client(poison)  # constructed AFTER patching (see patch_cohere)
    try:
        with rewind.record(trace_path):
            emb = client.embed(
                model="embed-v4.0", texts=["hello"], input_type="search_query",
                embedding_types=["float"],
            )
            rr = client.rerank(
                model="rerank-v3.5", query="best pizza",
                documents=["pasta place", "pizza palace"],
            )
        assert emb.embeddings.float_[0] == [0.25, -0.5, 0.75]
        assert rr.results[0].relevance_score == pytest.approx(0.98)

        names = [e.name for e in rewind.Trace.load(trace_path)]
        assert names == ["cohere.embed", "cohere.rerank"]

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            emb2 = client.embed(
                model="embed-v4.0", texts=["hello"], input_type="search_query",
                embedding_types=["float"],
            )
            rr2 = client.rerank(
                model="rerank-v3.5", query="best pizza",
                documents=["pasta place", "pizza palace"],
            )
        assert not isinstance(emb2, dict) and not isinstance(rr2, dict)
        assert emb2.embeddings.float_[0] == [0.25, -0.5, 0.75]
        assert [r.index for r in rr2.results] == [1, 0]
    finally:
        unpatch()


def test_patch_cohere_reversible_and_registered():
    from rewind.integrations import _PATCHERS

    assert "cohere" in _PATCHERS
    original = cohere.ClientV2.chat
    unpatch = rewind.patch_cohere()
    assert cohere.ClientV2.chat is not original
    unpatch()
    assert cohere.ClientV2.chat is original


# -- legacy v1 Client/AsyncClient: embed + rerank (embeddings-perspective) ----
#
# cohere.Client/AsyncClient are the LEGACY (pre-v2) API surface: still widely
# used (e.g. via LangChain's CohereEmbeddings historically wraps v1's
# Client.embed). v1's embed/rerank are DISTINCT function objects from
# ClientV2's (confirmed: neither inherited nor shared), so patching V2 alone
# leaves v1-client agents unrecorded -- they'd go LIVE on replay. v1 chat/
# chat_stream are deliberately NOT covered (deprecated endpoint, out of
# scope for the embeddings-perspective audit that motivated this).

V1_FLOATS_BODY = {
    "id": "emb-v1-floats",
    "response_type": "embeddings_floats",
    "texts": ["hello"],
    "embeddings": [[0.4, 0.5, 0.6]],
    "meta": {"billed_units": {"input_tokens": 2}},
}

V1_BYTYPE_BODY = {
    "id": "emb-v1-bytype",
    "response_type": "embeddings_by_type",
    "texts": ["hello"],
    "embeddings": {"float": [[0.7, 0.8]]},
    "meta": {"billed_units": {"input_tokens": 2}},
}


def _v1_handler(poison, body):
    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        path = request.url.path
        if path.endswith("/rerank"):
            return httpx.Response(200, json=RERANK_BODY)
        return httpx.Response(200, json=body)

    return handler


def test_v1_client_embed_without_embedding_types_reviving_floats_shape(trace_path):
    """v1 Client.embed's response shape DEPENDS on whether embedding_types was
    passed (unlike V2, where it's a required param and the shape is fixed).
    Omitting it -- the common case -- must revive as EmbeddingsFloatsEmbedResponse,
    not be miscast as the by-type shape."""
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    try:
        client = cohere.Client(
            api_key="ck-test",
            httpx_client=httpx.Client(
                transport=httpx.MockTransport(_v1_handler(poison, V1_FLOATS_BODY))
            ),
        )
        with rewind.record(trace_path):
            live = client.embed(texts=["hello"], model="embed-v4.0")
        assert live.embeddings[0] == [0.4, 0.5, 0.6]
        assert rewind.Trace.load(trace_path).events[0].name == "cohere.v1.embed"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.embed(texts=["hello"], model="embed-v4.0")
        assert type(replayed).__name__ == "EmbeddingsFloatsEmbedResponse"
        assert replayed.embeddings[0] == [0.4, 0.5, 0.6]
    finally:
        unpatch()


def test_v1_client_embed_with_embedding_types_reviving_bytype_shape(trace_path):
    """The other shape: embedding_types=[...] passed -> by-type response.
    Same code path must discriminate correctly the other way too."""
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    try:
        client = cohere.Client(
            api_key="ck-test",
            httpx_client=httpx.Client(
                transport=httpx.MockTransport(_v1_handler(poison, V1_BYTYPE_BODY))
            ),
        )
        with rewind.record(trace_path):
            live = client.embed(
                texts=["hello"], model="embed-v4.0", embedding_types=["float"]
            )
        assert live.embeddings.float_[0] == [0.7, 0.8]

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.embed(
                texts=["hello"], model="embed-v4.0", embedding_types=["float"]
            )
        assert type(replayed).__name__ == "EmbeddingsByTypeEmbedResponse"
        assert replayed.embeddings.float_[0] == [0.7, 0.8]
    finally:
        unpatch()


def test_v1_client_rerank_records_and_replays(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    try:
        client = cohere.Client(
            api_key="ck-test",
            httpx_client=httpx.Client(
                transport=httpx.MockTransport(_v1_handler(poison, V1_FLOATS_BODY))
            ),
        )
        with rewind.record(trace_path):
            live = client.rerank(
                model="rerank-v3.5", query="best pizza",
                documents=["pasta place", "pizza palace"],
            )
        assert live.results[0].relevance_score == pytest.approx(0.98)
        assert rewind.Trace.load(trace_path).events[0].name == "cohere.v1.rerank"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.rerank(
                model="rerank-v3.5", query="best pizza",
                documents=["pasta place", "pizza palace"],
            )
        assert type(replayed).__name__ == "RerankResponse"
        assert [r.index for r in replayed.results] == [1, 0]
    finally:
        unpatch()


def test_v1_async_client_embed_and_rerank(trace_path):
    import asyncio

    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    try:
        client = cohere.AsyncClient(
            api_key="ck-test",
            httpx_client=httpx.AsyncClient(
                transport=httpx.MockTransport(_v1_handler(poison, V1_FLOATS_BODY))
            ),
        )

        async def run():
            emb = await client.embed(texts=["hello"], model="embed-v4.0")
            rr = await client.rerank(
                model="rerank-v3.5", query="q", documents=["a", "b"]
            )
            return emb.embeddings[0], rr.results[0].relevance_score

        with rewind.record(trace_path):
            live = asyncio.run(run())
        assert live == ([0.4, 0.5, 0.6], pytest.approx(0.98))

        poison["on"] = True
        with rewind.replay(trace_path, match="parallel",
                           require_full_consumption=True):
            replayed = asyncio.run(run())
        assert replayed[0] == [0.4, 0.5, 0.6]
        assert replayed[1] == pytest.approx(0.98)
    finally:
        unpatch()


def test_v2_client_still_used_when_v1_also_patched(trace_path):
    """Patching v1 must not disturb v2 -- they're genuinely separate methods
    on separate classes, both patched by the SAME patch_cohere() call."""
    poison = {"on": False}
    unpatch = rewind.patch_cohere()
    client_v2 = _client(poison)
    try:
        with rewind.record(trace_path):
            client_v2.embed(
                model="embed-v4.0", texts=["hello"], input_type="search_query",
                embedding_types=["float"],
            )
        assert rewind.Trace.load(trace_path).events[0].name == "cohere.embed"
        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client_v2.embed(
                model="embed-v4.0", texts=["hello"], input_type="search_query",
                embedding_types=["float"],
            )
        assert replayed.embeddings.float_[0] == [0.25, -0.5, 0.75]
    finally:
        unpatch()


def test_chat_with_tool_calls_and_response_format(trace_path):
    """tools= and response_format= flow through the SAME chat surface already
    patched -- verify that holds for real, including that tool_calls survive
    the typed revival round-trip."""
    poison = {"on": False}

    TOOL_BODY = {
        "id": "chat-tool-1",
        "message": {
            "role": "assistant", "content": [], "tool_plan": "checking weather",
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_weather",
                             "arguments": '{"city": "Paris"}'},
            }],
        },
        "finish_reason": "TOOL_CALL",
        "usage": {"billed_units": {"input_tokens": 15, "output_tokens": 10}},
    }

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        import json as _json

        body = _json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "get_weather"
        return httpx.Response(200, json=TOOL_BODY)

    unpatch = rewind.patch_cohere()
    client = cohere.ClientV2(
        api_key="ck-test",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather", "description": "Get the weather",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}}},
        },
    }]
    try:
        with rewind.record(trace_path):
            live = client.chat(
                model="command-r", messages=[{"role": "user", "content": "weather?"}],
                tools=tools,
            )
        assert live.message.tool_calls[0].function.name == "get_weather"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.chat(
                model="command-r", messages=[{"role": "user", "content": "weather?"}],
                tools=tools,
            )
        assert not isinstance(replayed, dict)
        rcall = replayed.message.tool_calls[0]
        assert rcall.function.name == "get_weather"
        assert rcall.function.arguments == '{"city": "Paris"}'
    finally:
        unpatch()
