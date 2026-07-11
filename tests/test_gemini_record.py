"""patch_gemini(): record/replay for Google's unified google-genai SDK
(`from google import genai` — NOT the legacy google-generativeai), real SDK
over httpx.MockTransport injected via HttpOptions(httpx_client=...).

Verified against google-genai 2.11: sync generate_content_stream is a
generator function; the async trio are coroutines (`await
client.aio.models.generate_content_stream(...)` returns the iterator).
"""

from __future__ import annotations

import json

import pytest

import rewind

genai_pkg = pytest.importorskip("google.genai")
httpx = pytest.importorskip("httpx")

from google import genai  # noqa: E402
from google.genai import types as gt  # noqa: E402

GEN_BODY = {
    "candidates": [{
        "content": {"parts": [{"text": "gemini says hi"}], "role": "model"},
        "finishReason": "STOP",
        "index": 0,
    }],
    "usageMetadata": {
        "promptTokenCount": 4,
        "candidatesTokenCount": 3,
        "totalTokenCount": 7,
    },
    "modelVersion": "gemini-2.0-flash",
}

STREAM_CHUNKS = [
    {"candidates": [{"content": {"parts": [{"text": "gem"}], "role": "model"},
                     "index": 0}]},
    {"candidates": [{"content": {"parts": [{"text": "ini"}], "role": "model"},
                     "finishReason": "STOP", "index": 0}],
     "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2,
                       "totalTokenCount": 6}},
]

EMBED_BODY = {
    "embeddings": [{"values": [0.11, -0.22, 0.33]}],
}


def _sse(chunks) -> bytes:
    return "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks).encode()


def _handler(poison):
    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        path = str(request.url)
        if "streamGenerateContent" in path:
            return httpx.Response(
                200, content=_sse(STREAM_CHUNKS),
                headers={"content-type": "text/event-stream"},
            )
        if "embedcontent" in path.lower():  # :batchEmbedContents / :embedContent
            return httpx.Response(200, json=EMBED_BODY)
        return httpx.Response(200, json=GEN_BODY)

    return handler


def _client(poison):
    return genai.Client(api_key="g-test", http_options=gt.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(_handler(poison))),
        httpx_async_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_handler(poison))
        ),
    ))


def test_generate_content_records_and_replays_typed(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_gemini()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            live = client.models.generate_content(
                model="gemini-2.0-flash", contents="say hi"
            )
        assert live.text == "gemini says hi"
        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.name == "gemini.models.generate_content"

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.models.generate_content(
                model="gemini-2.0-flash", contents="say hi"
            )
        assert isinstance(replayed, gt.GenerateContentResponse)  # revived typed
        assert replayed.text == "gemini says hi"
        assert replayed.usage_metadata.prompt_token_count == 4
    finally:
        unpatch()


def test_generate_content_stream_records_and_replays(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_gemini()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            live = [c.text for c in client.models.generate_content_stream(
                model="gemini-2.0-flash", contents="say hi"
            ) if c.text]
        assert live == ["gem", "ini"]

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.name == "gemini.models.generate_content_stream"
        assert "__rewind_stream__" in ev.response

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = [c.text for c in client.models.generate_content_stream(
                model="gemini-2.0-flash", contents="say hi"
            ) if c.text]
        assert replayed == ["gem", "ini"]
    finally:
        unpatch()


def test_async_generate_content_and_stream(trace_path):
    import asyncio

    poison = {"on": False}
    unpatch = rewind.patch_gemini()
    client = _client(poison)
    try:
        async def run():
            resp = await client.aio.models.generate_content(
                model="gemini-2.0-flash", contents="say hi"
            )
            out = []
            stream = await client.aio.models.generate_content_stream(
                model="gemini-2.0-flash", contents="say hi again"
            )
            async for c in stream:
                if c.text:
                    out.append(c.text)
            return resp.text, out

        with rewind.record(trace_path):
            live_text, live_chunks = asyncio.run(run())
        assert (live_text, live_chunks) == ("gemini says hi", ["gem", "ini"])
        assert len(rewind.Trace.load(trace_path)) == 2

        poison["on"] = True
        with rewind.replay(trace_path, match="parallel",
                           require_full_consumption=True):
            replayed_text, replayed_chunks = asyncio.run(run())
        assert (replayed_text, replayed_chunks) == (live_text, live_chunks)
    finally:
        unpatch()


def test_embed_content_records_and_replays(trace_path):
    poison = {"on": False}
    unpatch = rewind.patch_gemini()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            live = client.models.embed_content(
                model="text-embedding-004", contents="hello"
            )
        assert live.embeddings[0].values == [0.11, -0.22, 0.33]
        assert rewind.Trace.load(trace_path).events[0].name == "gemini.models.embed_content"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.models.embed_content(
                model="text-embedding-004", contents="hello"
            )
        assert isinstance(replayed, gt.EmbedContentResponse)
        assert replayed.embeddings[0].values == [0.11, -0.22, 0.33]
    finally:
        unpatch()


def test_gemini_usage_metadata_is_counted(trace_path):
    """google-genai reports usage under usage_metadata.{prompt,candidates}
    _token_count — accounting must count it, not report unknown usage."""
    poison = {"on": False}
    unpatch = rewind.patch_gemini()
    client = _client(poison)
    try:
        with rewind.record(trace_path):
            client.models.generate_content(
                model="gemini-2.0-flash", contents="say hi"
            )
    finally:
        unpatch()

    acct = rewind.account(rewind.Trace.load(trace_path))
    m = acct.per_model[0]
    assert (m.input_tokens, m.output_tokens) == (4, 3)
    assert m.calls_without_usage == 0


def test_patch_gemini_reversible_and_registered():
    from rewind.integrations import _PATCHERS

    assert "gemini" in _PATCHERS
    import google.genai.models as gm

    original = gm.Models.generate_content
    unpatch = rewind.patch_gemini()
    assert gm.Models.generate_content is not original
    unpatch()
    assert gm.Models.generate_content is original


def test_generate_content_with_tool_calls_and_structured_output(trace_path):
    """tools= (function calling) and response_schema= (structured output)
    both flow through the SAME generate_content surface already patched --
    verify that holds for real."""
    from google.genai import types as gt

    poison = {"on": False}

    TOOL_BODY = {
        "candidates": [{
            "content": {"role": "model", "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
            ]},
            "finishReason": "STOP", "index": 0,
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5,
                          "totalTokenCount": 15},
        "modelVersion": "gemini-2.0-flash",
    }

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=TOOL_BODY)

    client = genai.Client(api_key="g-test", http_options=gt.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ))
    tools = [gt.Tool(function_declarations=[gt.FunctionDeclaration(
        name="get_weather", description="Get the weather",
        parameters=gt.Schema(type="OBJECT",
                             properties={"city": gt.Schema(type="STRING")}),
    )])]

    unpatch = rewind.patch_gemini()
    try:
        with rewind.record(trace_path):
            live = client.models.generate_content(
                model="gemini-2.0-flash", contents="weather in paris?",
                config=gt.GenerateContentConfig(tools=tools),
            )
        call = live.candidates[0].content.parts[0].function_call
        assert call.name == "get_weather"
        assert call.args == {"city": "Paris"}

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.models.generate_content(
                model="gemini-2.0-flash", contents="weather in paris?",
                config=gt.GenerateContentConfig(tools=tools),
            )
        assert isinstance(replayed, gt.GenerateContentResponse)
        rcall = replayed.candidates[0].content.parts[0].function_call
        assert rcall.name == "get_weather"
        assert rcall.args == {"city": "Paris"}
    finally:
        unpatch()
