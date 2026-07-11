"""patch_openai(): record/replay the OpenAI **Responses API**
(`client.responses.create(...)`), driven against the real openai SDK over an
httpx.MockTransport.

The Responses API reaches the network by a different path than
`chat.completions.create`, and the OpenAI Agents SDK (>=0.18) uses it BY
DEFAULT (`_use_responses_by_default=True`). If rewind doesn't patch it, an
agent built on the Responses API goes live during record (recording zero
events) and hits the network again during replay -- crashing offline.

Pattern: record live against a MockTransport, then replay with the transport
POISONED to raise on any socket. Replay must return the revived Response and
touch the network zero times.
"""

from __future__ import annotations

import asyncio
import json

import pytest

import rewind
from rewind.integrations import patch_openai


def _sse(events: list[dict]) -> bytes:
    return "".join(
        "event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n" for e in events
    ).encode()


_STREAM_EVENTS = [
    {
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-4o",
            "status": "in_progress", "output": [], "parallel_tool_calls": False,
            "tool_choice": "auto", "tools": [], "usage": None,
        },
    },
    {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "msg_1",
     "output_index": 0, "content_index": 0, "delta": "hel", "logprobs": []},
    {"type": "response.output_text.delta", "sequence_number": 2, "item_id": "msg_1",
     "output_index": 0, "content_index": 0, "delta": "lo", "logprobs": []},
    {
        "type": "response.completed",
        "sequence_number": 3,
        "response": {
            "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-4o",
            "status": "completed",
            "output": [{"id": "msg_1", "type": "message", "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hello",
                                     "annotations": []}]}],
            "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        },
    },
]


def _response_body(model: str, text: str = "hello from responses") -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": model,
        "status": "completed",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": text, "annotations": []}
                ],
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _build_client(handler):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    return openai.OpenAI(
        api_key="sk-test",
        base_url="https://mock.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _build_async_client(handler):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    return openai.AsyncOpenAI(
        api_key="sk-test",
        base_url="https://mock.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_responses_create_replays_offline(tmp_path):
    """`client.responses.create(model=..., input=...)` records live and replays
    from the trace without any network call, returning the revived typed
    Response."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    def call(client):
        return client.responses.create(model="gpt-4o", input="say hi")

    path = tmp_path / "responses_create.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec.output_text == "hello from responses"

        poison["on"] = True  # any network attempt now raises
        with rewind.replay(path):
            rep = call(_build_client(handler))  # must not go live, must not crash
        from openai.types.responses import Response

        assert isinstance(rep, Response), f"replay lost the typed Response: {type(rep)}"
        assert rep.output_text == "hello from responses"
    finally:
        unpatch()


def test_responses_create_stream_replays_offline(tmp_path):
    """`client.responses.create(stream=True)` records the event sequence and
    replays it as revived typed stream events without any network call."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(_STREAM_EVENTS)
        )

    def call(client):
        deltas = []
        for ev in client.responses.create(model="gpt-4o", input="hi", stream=True):
            if ev.type == "response.output_text.delta":
                deltas.append(ev.delta)
        return deltas

    path = tmp_path / "responses_stream.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec == ["hel", "lo"]

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        assert rep == ["hel", "lo"]
    finally:
        unpatch()


def test_async_responses_create_replays_offline(tmp_path):
    """Async twin: `await client.responses.create(...)` records and replays
    offline without touching the network."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    async def call(client):
        return await client.responses.create(model="gpt-4o", input="say hi")

    path = tmp_path / "responses_acreate.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = asyncio.run(call(_build_async_client(handler)))
        assert rec.output_text == "hello from responses"

        poison["on"] = True
        with rewind.replay(path):
            rep = asyncio.run(call(_build_async_client(handler)))
        from openai.types.responses import Response

        assert isinstance(rep, Response), f"replay lost the typed Response: {type(rep)}"
        assert rep.output_text == "hello from responses"
    finally:
        unpatch()


def test_async_responses_create_stream_replays_offline(tmp_path):
    """Async twin of the streaming path: `await client.responses.create(
    stream=True)` replays the recorded event sequence offline."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(_STREAM_EVENTS)
        )

    async def call(client):
        deltas = []
        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        async for ev in stream:
            if ev.type == "response.output_text.delta":
                deltas.append(ev.delta)
        return deltas

    path = tmp_path / "responses_astream.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = asyncio.run(call(_build_async_client(handler)))
        assert rec == ["hel", "lo"]

        poison["on"] = True
        with rewind.replay(path):
            rep = asyncio.run(call(_build_async_client(handler)))
        assert rep == ["hel", "lo"]
    finally:
        unpatch()


def test_responses_with_raw_response_create_replays_offline(tmp_path):
    """`client.responses.with_raw_response.create(...)` then `.parse()` -- the
    raw-wrapper path frameworks use -- records the parsed Response and replays a
    shim whose `.parse()` returns the typed Response, touching no network."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    def call(client):
        raw = client.responses.with_raw_response.create(model="gpt-4o", input="hi")
        return raw.parse()

    path = tmp_path / "responses_raw_create.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec.output_text == "hello from responses"

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        from openai.types.responses import Response

        assert isinstance(rep, Response), f"replay lost the typed Response: {type(rep)}"
        assert rep.output_text == "hello from responses"
    finally:
        unpatch()


def test_async_responses_with_streaming_response_records_and_replays_offline(tmp_path):
    """The OpenAI Agents SDK's `Runner.run_streamed` streams via
    `client.responses.with_streaming_response.create(...)` -> `__aenter__()` ->
    `await api_response.parse()` -> async-iterate. rewind previously PASSED this
    raw-SSE path through UNrecorded (0 events, live on replay); it must now
    record the event sequence and replay it offline."""
    pytest.importorskip("openai")
    pytest.importorskip("openai.resources.responses")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(_STREAM_EVENTS)
        )

    async def call(client):
        # Mirror the Agents SDK consumption exactly.
        cm = client.responses.with_streaming_response.create(
            model="gpt-4o", input="hi", stream=True
        )
        api_response = await cm.__aenter__()
        try:
            stream = await api_response.parse()
        except BaseException as exc:
            await cm.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        deltas = []
        async for ev in stream:
            if getattr(ev, "type", "") == "response.output_text.delta":
                deltas.append(ev.delta)
        _ = getattr(api_response, "request_id", None)  # SDK reads this
        await cm.__aexit__(None, None, None)
        return deltas

    path = tmp_path / "responses_ws_async.rewind"
    unpatch = patch_openai()
    try:
        import warnings

        from rewind.trace import LossySerializationWarning

        with warnings.catch_warnings():
            # Recording this path must NOT warn that it's unrecorded -- it IS now.
            warnings.simplefilter("error", LossySerializationWarning)
            with rewind.record(path):
                rec = asyncio.run(call(_build_async_client(handler)))
        assert rec == ["hel", "lo"]
        assert len(rewind.Trace.load(path).events) == 1  # was 0: unrecorded

        poison["on"] = True  # any socket now raises
        with rewind.replay(path):
            rep = asyncio.run(call(_build_async_client(handler)))
        assert rep == ["hel", "lo"]
    finally:
        unpatch()


def test_sync_responses_with_streaming_response_records_and_replays_offline(tmp_path):
    """Sync twin: `with client.responses.with_streaming_response.create(...) as
    api_response: api_response.parse()` records and replays offline."""
    pytest.importorskip("openai")
    pytest.importorskip("openai.resources.responses")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(_STREAM_EVENTS)
        )

    def call(client):
        deltas = []
        with client.responses.with_streaming_response.create(
            model="gpt-4o", input="hi", stream=True
        ) as api_response:
            for ev in api_response.parse():
                if getattr(ev, "type", "") == "response.output_text.delta":
                    deltas.append(ev.delta)
        return deltas

    path = tmp_path / "responses_ws_sync.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec == ["hel", "lo"]
        assert len(rewind.Trace.load(path).events) == 1

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        assert rep == ["hel", "lo"]
    finally:
        unpatch()


def _weather_body() -> dict:
    b = _response_body("gpt-4o-2024-08-06", text='{"city": "Tokyo", "temp_c": 9}')
    return b


def test_responses_parse_structured_output_replays_offline(tmp_path):
    """`client.responses.parse(text_format=Model, ...)` (structured output)
    records and replays offline, reviving the typed `output_parsed`."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: int

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_weather_body())

    def call(client):
        return client.responses.parse(
            model="gpt-4o", input="weather in Tokyo?", text_format=Weather
        )

    path = tmp_path / "responses_parse.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec.output_parsed == Weather(city="Tokyo", temp_c=9)

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        parsed = rep.output_parsed
        assert isinstance(parsed, Weather), f"replay lost typed model: {type(parsed)}"
        assert parsed == Weather(city="Tokyo", temp_c=9)
    finally:
        unpatch()


def test_responses_with_raw_response_parse_replays_offline(tmp_path):
    """`client.responses.with_raw_response.parse(...)` then `.parse()` on the
    wrapper replays the typed structured output offline."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: int

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_weather_body())

    def call(client):
        raw = client.responses.with_raw_response.parse(
            model="gpt-4o", input="weather?", text_format=Weather
        )
        return raw.parse()

    path = tmp_path / "responses_raw_parse.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec.output_parsed == Weather(city="Tokyo", temp_c=9)

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        assert rep.output_parsed == Weather(city="Tokyo", temp_c=9)
    finally:
        unpatch()


def _full_stream_events() -> list[dict]:
    """A complete Responses event sequence the SDK's `.stream()` accumulator
    accepts (output_item/content_part added+done bracketing the text deltas)."""
    resp_done = {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-4o",
        "status": "completed",
        "output": [{"id": "msg_1", "type": "message", "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hello",
                                 "annotations": []}]}],
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }
    resp_prog = {**resp_done, "status": "in_progress", "output": [], "usage": None}
    msg_empty = {"id": "msg_1", "type": "message", "role": "assistant",
                 "status": "in_progress", "content": []}
    msg_done = {"id": "msg_1", "type": "message", "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}]}
    part_empty = {"type": "output_text", "text": "", "annotations": []}
    part_done = {"type": "output_text", "text": "hello", "annotations": []}
    raw = [
        {"type": "response.created", "response": resp_prog},
        {"type": "response.in_progress", "response": resp_prog},
        {"type": "response.output_item.added", "output_index": 0, "item": msg_empty},
        {"type": "response.content_part.added", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "part": part_empty},
        {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "delta": "hel", "logprobs": []},
        {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "delta": "lo", "logprobs": []},
        {"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "text": "hello", "logprobs": []},
        {"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "part": part_done},
        {"type": "response.output_item.done", "output_index": 0, "item": msg_done},
        {"type": "response.completed", "response": resp_done},
    ]
    for i, e in enumerate(raw):
        e["sequence_number"] = i
    return raw


def test_responses_stream_helper_replays_offline(tmp_path):
    """The `client.responses.stream(...)` context-manager helper is
    `partial(self.create, stream=True)` under the hood, so the create patch
    covers it transitively: iterating events AND `get_final_response()` replay
    offline with no network. This guards that transitive coverage."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            content=_sse(_full_stream_events()),
        )

    def call(client):
        with client.responses.stream(model="gpt-4o", input="hi") as s:
            text = "".join(
                e.delta for e in s if e.type == "response.output_text.delta"
            )
            final = s.get_final_response()
        return text, final.output_text

    path = tmp_path / "responses_stream_helper.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call(_build_client(handler))
        assert rec == ("hello", "hello")

        poison["on"] = True
        with rewind.replay(path):
            rep = call(_build_client(handler))
        assert rep == ("hello", "hello")
    finally:
        unpatch()


def test_async_responses_with_raw_response_create_replays_offline(tmp_path):
    """Async raw-wrapper create branch: `await
    client.responses.with_raw_response.create(...)` then `.parse()`."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    async def call(client):
        raw = await client.responses.with_raw_response.create(model="gpt-4o", input="hi")
        return raw.parse()

    path = tmp_path / "responses_araw_create.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = asyncio.run(call(_build_async_client(handler)))
        assert rec.output_text == "hello from responses"

        poison["on"] = True
        with rewind.replay(path):
            rep = asyncio.run(call(_build_async_client(handler)))
        assert rep.output_text == "hello from responses"
    finally:
        unpatch()


def test_async_responses_parse_and_raw_parse_replay_offline(tmp_path):
    """Async parse branches (plain + raw wrapper) both revive the typed
    `output_parsed` offline."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: int

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        return httpx.Response(200, json=_weather_body())

    async def call_plain(client):
        return await client.responses.parse(
            model="gpt-4o", input="weather?", text_format=Weather
        )

    async def call_raw(client):
        raw = await client.responses.with_raw_response.parse(
            model="gpt-4o", input="weather?", text_format=Weather
        )
        return raw.parse()

    for label, fn in (("plain", call_plain), ("raw", call_raw)):
        path = tmp_path / f"responses_aparse_{label}.rewind"
        unpatch = patch_openai()
        try:
            with rewind.record(path):
                rec = asyncio.run(fn(_build_async_client(handler)))
            assert rec.output_parsed == Weather(city="Tokyo", temp_c=9)

            poison["on"] = True
            with rewind.replay(path):
                rep = asyncio.run(fn(_build_async_client(handler)))
            assert rep.output_parsed == Weather(city="Tokyo", temp_c=9), label
            poison["on"] = False
        finally:
            unpatch()


# -- regression: real-SDK cross-version fidelity (found via OpenAI Agents SDK) --

def _function_call_body(*, in_tok=12, out_tok=8) -> dict:
    """A Responses body whose single output item is a function_call carrying
    ONLY the keys the wire actually sends -- no SDK-declared extras."""
    return {
        "id": "resp_fc", "object": "response", "created_at": 0,
        "model": "gpt-4o-2024-08-06", "status": "completed",
        "output": [{"id": "fc_1", "type": "function_call", "status": "completed",
                    "call_id": "c1", "name": "get_weather",
                    "arguments": '{"city": "Paris"}'}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }


def test_responses_recording_only_persists_api_set_fields(tmp_path):
    """rewind must record a response with `exclude_unset`, not a full
    model_dump. A full dump materializes every SDK-declared field, incl. ones
    the API never sent (e.g. `function_call.namespace=None`, `usage...
    cache_write_tokens` on openai>=2.45). Those phantom fields (a) break strict
    revival and (b) get marked "set" on the revived object, so a MULTI-TURN
    agent re-serializes them into the next request and diverges strict replay
    (surfaced by the real OpenAI Agents SDK). Guard: the recorded output item
    carries only the keys the wire payload had."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from rewind.trace import Trace

    sent_keys = {"id", "type", "status", "call_id", "name", "arguments"}

    def handler(request):
        return httpx.Response(200, json=_function_call_body())

    path = tmp_path / "responses_exclude_unset.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            _build_client(handler).responses.create(model="gpt-4o", input="hi")
        item = Trace.load(str(path)).events[0].response["output"][0]
        extra = set(item) - sent_keys
        assert not extra, f"recording materialized unset fields: {sorted(extra)}"
    finally:
        unpatch()


def test_responses_replay_yields_typed_response_with_working_usage(tmp_path):
    """Replay must revive a typed `Response` (via the SDK's lenient
    construct_type), NOT a raw dict, even when the recorded usage omits fields a
    newer SDK types as required (openai 2.45's `cache_write_tokens`). Before the
    fix, strict `model_validate` rejected the recorded None and rewind leaked the
    dict -- frameworks then crashed on `response.usage`."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from openai.types.responses import Response

    def handler(request):
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    path = tmp_path / "responses_typed_usage.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            _build_client(handler).responses.create(model="gpt-4o", input="hi")
        with rewind.replay(path):
            rep = _build_client(handler).responses.create(model="gpt-4o", input="hi")
        assert isinstance(rep, Response), f"replay leaked a {type(rep).__name__}"
        assert rep.usage.input_tokens == 5          # typed usage, not a dict
        assert rep.output_text == "hello from responses"
    finally:
        unpatch()


def test_patch_openai_covers_azure_openai_client(tmp_path):
    """Documented README claim, verified: patch_openai() covers AzureOpenAI
    for free -- it's a subclass of OpenAI that only overrides __init__ (auth
    + azure_endpoint/api_version/deployment URL construction), inheriting
    .chat/.embeddings unmodified, so the class-level patch on Completions/
    Embeddings applies regardless. Exercised over Azure's genuinely
    different wire path (api-version query param, /openai/deployments/<name>/
    ... URL shape), not just a base_url swap on the public client."""
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        assert "api-version" in str(request.url), (
            f"not an Azure-shaped request: {request.url}"
        )
        return httpx.Response(200, json=_response_body("gpt-4o-2024-08-06"))

    client = openai.AzureOpenAI(
        api_key="azure-test-key",
        azure_endpoint="https://my-resource.openai.azure.com",
        api_version="2024-10-21",
        azure_deployment="gpt-4o-deployment",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    path = tmp_path / "azure.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            live = client.responses.create(model="gpt-4o-deployment", input="hi")
        assert rewind.Trace.load(path).events[0].name == "openai.responses.create"

        poison["on"] = True
        with rewind.replay(path, require_full_consumption=True):
            replayed = client.responses.create(
                model="gpt-4o-deployment", input="hi"
            )
        assert replayed.output_text == live.output_text == "hello from responses"
    finally:
        unpatch()
