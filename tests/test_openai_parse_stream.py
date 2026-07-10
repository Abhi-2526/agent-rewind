"""Extended patch_openai() coverage: chat.completions.parse() (structured
output), the chat.completions.stream() context-manager helper, and the
with_raw_response / with_streaming_response wrappers.

These tests inject a FAKE openai module into sys.modules (whether or not the
real SDK is installed), so revival deliberately degrades to the recorded dict
(the documented best-effort path, now accompanied by ReviveFallbackWarning);
round-trip equality is asserted against the live `.model_dump()`. Real-SDK
behavior is covered separately by the httpx.MockTransport suites
(test_openai_responses.py, test_anthropic_integration.py). The fake SDK models
the real call paths: .stream() internally calls self.create(stream=True) and
wraps it in a ChatCompletionStream-shaped object that reads
raw_stream.response, exactly like openai>=1.40.
"""

from __future__ import annotations

import asyncio
import types
import warnings

import pytest

import rewind
from conftest import shadow_module
from rewind.integrations import (
    AsyncRecordingStream,
    AsyncReplayStream,
    RecordingStream,
    ReplayStream,
    _revive_openai_parsed,
    patch_openai,
)


class _Model:
    """Stands in for a user's pydantic response_format class."""


def _parsed_completion(model: str) -> "_Parsed":
    return _Parsed({
        "id": "chatcmpl-1", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": '{"x": 1}',
                                 "parsed": {"x": 1}}}],
    })


class _Parsed:
    def __init__(self, data: dict) -> None:
        self._data = data
        self.choices = [_Choice(c) for c in data["choices"]]

    def model_dump(self) -> dict:
        return dict(self._data)


class _Choice:
    def __init__(self, d: dict) -> None:
        self.message = _Message(d["message"])


class _Message:
    def __init__(self, d: dict) -> None:
        self.parsed = d.get("parsed")
        self.content = d.get("content")


class _Chunk:
    """A ChatCompletionChunk-shaped object: all fields exposed as attributes
    (like the real SDK), plus .object and model_dump()."""

    def __init__(self, data: dict) -> None:
        self._data = dict(data)
        self.__dict__.update(data)
        self.object = "chat.completion.chunk"

    def model_dump(self) -> dict:
        return dict(self._data)


def _norm(c):
    """Normalize a chunk to its dict form (live objects vs replayed dicts)."""
    return c.model_dump() if hasattr(c, "model_dump") else c


_STREAM_CHUNKS = [
    {"id": "c", "object": "chat.completion.chunk", "model": "gpt-4o",
     "choices": [{"index": 0, "delta": {"content": "he"}}]},
    {"id": "c", "object": "chat.completion.chunk", "model": "gpt-4o",
     "choices": [{"index": 0, "delta": {"content": "llo"}}]},
]


def _obj_or_key(o, key):
    if isinstance(o, dict):
        return o.get(key)
    return getattr(o, key, None)


class _FakeRawResponse:
    """Stand-in for the SDK's LegacyAPIResponse (with_raw_response path)."""

    def __init__(self, parsed):
        self._parsed = parsed

    def parse(self):
        return self._parsed


# Stands in for the raw SSE context manager `with_streaming_response.parse()`
# returns -- rewind can't record it faithfully and must pass it straight through.
_STREAMING_PARSE_SENTINEL = object()


class _FakeChatCompletionStream:
    """Mirrors openai.lib.streaming.ChatCompletionStream: reads
    raw_stream.response, iterates raw chunks filtering by object type, and
    close() aborts via response.close(). Tolerates dict chunks (replay w/o the
    real SDK) as well as objects (live)."""

    def __init__(self, raw_stream) -> None:
        self._raw = raw_stream
        self._response = raw_stream.response  # the attribute rewind must expose
        self._events: list = []

    def __iter__(self):
        for chunk in self._raw:
            if _obj_or_key(chunk, "object") == "chat.completion.chunk":
                self._events.append(chunk)
                yield chunk

    def get_final_completion(self):
        for _ in self:  # drain
            pass
        text = "".join(
            _norm(c)["choices"][0]["delta"].get("content") or "" for c in self._events
        )
        return _Parsed({
            "id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text,
                                     "parsed": {"text": text}}}],
        })

    def close(self):
        self._response.close()


class _FakeStreamManager:
    def __init__(self, make_raw) -> None:
        self._make_raw = make_raw
        self._stream = None

    def __enter__(self) -> _FakeChatCompletionStream:
        raw = self._make_raw()  # -> self.create(stream=True) (class-patched)
        self._stream = _FakeChatCompletionStream(raw)
        return self._stream

    def __exit__(self, *exc) -> None:
        self._stream.close()


class _FakeAsyncChatCompletionStream:
    def __init__(self, raw_stream) -> None:
        self._raw = raw_stream
        self._response = raw_stream.response
        self._events: list = []

    def __aiter__(self):
        async def gen():
            async for chunk in self._raw:
                if _obj_or_key(chunk, "object") == "chat.completion.chunk":
                    self._events.append(chunk)
                    yield chunk
        return gen()

    async def get_final_completion(self):
        async for _ in self:
            pass
        return _Parsed({
            "id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "hello",
                                     "parsed": {"text": "hello"}}}],
        })

    async def close(self):
        await self._response.aclose()


class _FakeAsyncStreamManager:
    def __init__(self, make_raw) -> None:
        self._make_raw = make_raw
        self._stream = None

    async def __aenter__(self) -> _FakeAsyncChatCompletionStream:
        raw = await self._make_raw()
        self._stream = _FakeAsyncChatCompletionStream(raw)
        return self._stream

    async def __aexit__(self, *exc) -> None:
        await self._stream.close()


@pytest.fixture
def fake_openai(monkeypatch):
    mod = types.ModuleType("openai")

    class Completions:
        live_calls = 0
        parse_calls = 0

        def create(self, *args, **kwargs):
            Completions.live_calls += 1
            if kwargs.get("stream"):
                def gen():
                    for c in _STREAM_CHUNKS:
                        yield _Chunk(dict(c))
                return gen()
            hdr = (kwargs.get("extra_headers") or {}).get("X-Stainless-Raw-Response")
            resp = {"choices": [{"message": {"content": "hi"}}]}
            return _FakeRawResponse(resp) if hdr == "true" else resp

        def parse(self, *args, **kwargs):
            Completions.parse_calls += 1
            parsed = _parsed_completion(kwargs.get("model", "gpt-4o"))
            # LangChain structured output: with_raw_response.parse() routes here
            # with the raw header and the SDK returns a LegacyAPIResponse whose
            # .parse() yields the ParsedChatCompletion.
            hdr = (kwargs.get("extra_headers") or {}).get("X-Stainless-Raw-Response")
            if hdr == "true":
                return _FakeRawResponse(parsed)
            if hdr == "stream":  # with_streaming_response.parse(): raw SSE ctx mgr
                return _STREAMING_PARSE_SENTINEL
            return parsed

        def stream(self, *args, **kwargs):
            return _FakeStreamManager(lambda: self.create(*args, stream=True, **kwargs))

    class AsyncCompletions:
        live_calls = 0
        parse_calls = 0

        async def create(self, *args, **kwargs):
            AsyncCompletions.live_calls += 1
            if kwargs.get("stream"):
                async def gen():
                    for c in _STREAM_CHUNKS:
                        yield _Chunk(dict(c))
                return gen()
            return {"choices": [{"message": {"content": "hi"}}]}

        async def parse(self, *args, **kwargs):
            AsyncCompletions.parse_calls += 1
            parsed = _parsed_completion(kwargs.get("model", "gpt-4o"))
            hdr = (kwargs.get("extra_headers") or {}).get("X-Stainless-Raw-Response")
            return _FakeRawResponse(parsed) if hdr == "true" else parsed

        def stream(self, *args, **kwargs):
            return _FakeAsyncStreamManager(lambda: self.create(*args, stream=True, **kwargs))

    completions_mod = types.ModuleType("openai.resources.chat.completions")
    completions_mod.Completions = Completions
    completions_mod.AsyncCompletions = AsyncCompletions
    chat_mod = types.ModuleType("openai.resources.chat")
    chat_mod.completions = completions_mod
    resources_mod = types.ModuleType("openai.resources")
    resources_mod.chat = chat_mod
    mod.resources = resources_mod
    shadow_module(monkeypatch, "openai", mod)
    return mod


# -- Layer A: .parse() ------------------------------------------------------


def test_patch_openai_parse_records_and_replays(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            out = client.parse(model="gpt-4o", messages=[], response_format=_Model)
        assert out.choices[0].message.parsed == {"x": 1}

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].name == "openai.chat.completions.parse"

        before = Completions.parse_calls
        with rewind.replay(trace_path):
            out2 = client.parse(model="gpt-4o", messages=[], response_format=_Model)
        assert out2["choices"][0]["message"]["parsed"] == {"x": 1}  # dict revive (no real openai)
        assert Completions.parse_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_async_parse_roundtrip(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()
        with rewind.record(trace_path):
            asyncio.run(client.parse(model="gpt-4o", messages=[], response_format=_Model))
        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].name == "openai.chat.completions.parse"
        before = AsyncCompletions.parse_calls
        with rewind.replay(trace_path):
            out2 = asyncio.run(client.parse(model="gpt-4o", messages=[], response_format=_Model))
        assert out2["choices"][0]["message"]["parsed"] == {"x": 1}
        assert AsyncCompletions.parse_calls == before
    finally:
        unpatch()


def test_patch_openai_parse_fingerprint_stable_with_model_class(fake_openai, tmp_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        p1, p2 = tmp_path / "a.rewind", tmp_path / "b.rewind"
        with rewind.record(p1):
            client.parse(model="gpt-4o", messages=[], response_format=_Model)
        with rewind.record(p2):
            client.parse(model="gpt-4o", messages=[], response_format=_Model)
        assert (rewind.Trace.load(p1).events[0].fingerprint
                == rewind.Trace.load(p2).events[0].fingerprint)
    finally:
        unpatch()


def test_patch_openai_parse_absent_on_old_sdk_is_noop(monkeypatch, trace_path):
    """A fake openai whose Completions lacks parse/stream is patched without
    error, and create still records."""
    mod = types.ModuleType("openai")

    class Completions:
        def create(self, *a, **k):
            return {"choices": [{"message": {"content": "hi"}}]}

    completions_mod = types.ModuleType("openai.resources.chat.completions")
    completions_mod.Completions = Completions
    chat_mod = types.ModuleType("openai.resources.chat")
    chat_mod.completions = completions_mod
    resources_mod = types.ModuleType("openai.resources")
    resources_mod.chat = chat_mod
    mod.resources = resources_mod
    shadow_module(monkeypatch, "openai", mod)

    unpatch = patch_openai()  # must not raise despite missing parse/stream
    try:
        with rewind.record(trace_path):
            Completions().create(model="gpt-4o", messages=[])
        assert rewind.Trace.load(trace_path).events[0].name == "openai.chat.completions.create"
    finally:
        unpatch()


# -- Layer B: stream stand-ins expose .response with close/aclose -----------


class _StubRecorder:
    def __init__(self):
        self.finalized = None
        self.chunks = []

    def add(self, c):
        self.chunks.append(c)

    def finalize(self, *, truncated=False, error=None):
        if self.finalized is None:
            self.finalized = {"truncated": truncated}


def test_stream_standins_expose_response_with_close():
    # Sync recording: response.close() finalizes the recorder (truncated).
    rec = _StubRecorder()
    rs = RecordingStream(iter([_Chunk(dict(_STREAM_CHUNKS[0]))]), rec, lambda o: o.model_dump())
    assert callable(rs.response.close)
    rs.response.close()
    assert rec.finalized == {"truncated": True}

    # Replay: response.close() is a harmless no-op.
    rep = ReplayStream([{"a": 1}])
    assert callable(rep.response.close)
    rep.response.close()  # must not raise

    # Async twins expose an awaitable aclose().
    arec = _StubRecorder()

    async def _adrive():
        async def agen():
            for c in _STREAM_CHUNKS:
                yield _Chunk(dict(c))
        ars = AsyncRecordingStream(agen(), arec, lambda o: o.model_dump())
        assert callable(ars.response.aclose)
        await ars.response.aclose()
        arep = AsyncReplayStream([{"a": 1}])
        await arep.response.aclose()  # no-op

    asyncio.run(_adrive())
    assert arec.finalized == {"truncated": True}


# -- Layer C: .stream() end-to-end via the create patch ---------------------


def test_patch_openai_stream_helper_records_and_replays(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                live = [_norm(c) for c in s]
        assert len(live) == 2

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].name == "openai.chat.completions.create"  # rides the create patch

        before = Completions.live_calls
        with rewind.replay(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                replayed = [_norm(c) for c in s]
        assert replayed == live
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_stream_get_final_completion_replays(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                final = s.get_final_completion()
        assert final.choices[0].message.content == "hello"

        with rewind.replay(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                rfinal = s.get_final_completion()
        assert rfinal.choices[0].message.content == "hello"
    finally:
        unpatch()


def test_patch_openai_stream_early_abort_records_partial(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                for _ in s:
                    break  # consume 1 chunk, abort

        tr = rewind.Trace.load(trace_path)
        from rewind.trace import STREAM_KEY, STREAM_TRUNCATED_KEY
        resp = tr.events[0].response
        assert resp.get(STREAM_TRUNCATED_KEY) is True
        assert len(resp[STREAM_KEY]) == 1

        with rewind.replay(trace_path):
            with client.stream(model="gpt-4o", messages=[]) as s:
                replayed = list(s)
        assert len(replayed) == 1
    finally:
        unpatch()


def test_patch_openai_async_stream_helper_roundtrip(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()

        async def consume():
            async with client.stream(model="gpt-4o", messages=[]) as s:
                return [_norm(c) async for c in s]

        with rewind.record(trace_path):
            live = asyncio.run(consume())
        before = AsyncCompletions.live_calls
        with rewind.replay(trace_path):
            replayed = asyncio.run(consume())
        assert replayed == live
        assert AsyncCompletions.live_calls == before
    finally:
        unpatch()


def test_parse_stream_patches_refcount_and_unpatch_restore(fake_openai):
    Completions = fake_openai.resources.chat.completions.Completions
    orig_parse = Completions.parse
    u1 = patch_openai()
    u2 = patch_openai()
    try:
        assert getattr(Completions.parse, "__rewind_patched__", False)
        u1()
        assert getattr(Completions.parse, "__rewind_patched__", False), "refcount>0 keeps parse patched"
        u2()
        assert Completions.parse is orig_parse
    finally:
        u1()
        u2()


# -- Layer D: with_raw_response (works) & with_streaming_response (guarded) --


def test_with_raw_response_create_intercepted_via_class_patch(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()

        def raw_create(**kw):  # SDK-shaped raw wrapper over the bound (patched) create
            kw.setdefault("extra_headers", {})["X-Stainless-Raw-Response"] = "true"
            return client.create(**kw)

        with rewind.record(trace_path):
            r = raw_create(model="gpt-4o", messages=[])
            assert r.parse()["choices"][0]["message"]["content"] == "hi"

        before = Completions.live_calls
        with rewind.replay(trace_path):
            r2 = raw_create(model="gpt-4o", messages=[])  # RawResponseShim offline
        assert r2.parse()["choices"][0]["message"]["content"] == "hi"
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_with_raw_response_parse_intercepted_via_class_patch(fake_openai, trace_path):
    """LangChain structured output (langchain_openai base.py) does
    `raw = client.chat.completions.with_raw_response.parse(**payload); raw.parse()`.
    On replay the parse patch must serve a RawResponseShim so `raw.parse()`
    returns the recorded ParsedChatCompletion -- not a bare dict that has no
    `.parse()` (which crashed real LangGraph ReAct agents offline)."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()

        def raw_parse(**kw):  # SDK-shaped raw wrapper over the bound (patched) parse
            kw.setdefault("extra_headers", {})["X-Stainless-Raw-Response"] = "true"
            return client.parse(**kw)

        with rewind.record(trace_path):
            r = raw_parse(model="gpt-4o", messages=[], response_format=_Model)
            assert r.parse().choices[0].message.parsed == {"x": 1}

        before = Completions.parse_calls
        with rewind.replay(trace_path):
            r2 = raw_parse(model="gpt-4o", messages=[], response_format=_Model)
        # The bug: r2 was the bare revived payload; raw.parse() then blew up.
        parsed = r2.parse()  # must not raise AttributeError offline
        parsed = parsed if isinstance(parsed, dict) else parsed.model_dump()
        assert parsed["choices"][0]["message"]["parsed"] == {"x": 1}
        assert Completions.parse_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_with_raw_response_async_parse_intercepted_via_class_patch(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()

        async def raw_parse(**kw):
            kw.setdefault("extra_headers", {})["X-Stainless-Raw-Response"] = "true"
            return await client.parse(**kw)

        with rewind.record(trace_path):
            r = asyncio.run(raw_parse(model="gpt-4o", messages=[], response_format=_Model))
            assert r.parse().choices[0].message.parsed == {"x": 1}

        before = AsyncCompletions.parse_calls
        with rewind.replay(trace_path):
            r2 = asyncio.run(raw_parse(model="gpt-4o", messages=[], response_format=_Model))
        parsed = r2.parse()
        parsed = parsed if isinstance(parsed, dict) else parsed.model_dump()
        assert parsed["choices"][0]["message"]["parsed"] == {"x": 1}
        assert AsyncCompletions.parse_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_with_streaming_response_parse_passes_through_with_warning(fake_openai, trace_path):
    """`with_streaming_response.parse()` sets the 'stream' raw header and returns
    a raw SSE context manager that rewind can't record faithfully. The parse
    patch must pass it straight through (untouched, unrecorded, with a warning) --
    exactly like the create patch -- instead of recording the object's lossy
    repr as a bogus event."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with rewind.record(trace_path):
                out = client.parse(
                    model="gpt-4o", messages=[], response_format=_Model,
                    extra_headers={"X-Stainless-Raw-Response": "stream"},
                )
        assert out is _STREAMING_PARSE_SENTINEL, "must pass the raw SSE object through untouched"
        assert any("stream" in str(w.message).lower() for w in caught), "must warn"
        assert len(rewind.Trace.load(trace_path).events) == 0, "must not record this path"
    finally:
        unpatch()


def test_with_streaming_response_stream_header_passes_through_with_warning(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with rewind.record(trace_path):
                out = client.create(
                    model="gpt-4o", messages=[],
                    extra_headers={"X-Stainless-Raw-Response": "stream"},
                )
        # Passed through to live (not recorded as a broken repr), with a warning.
        assert out == {"choices": [{"message": {"content": "hi"}}]}
        assert any("stream" in str(w.message).lower() for w in caught)
        assert len(rewind.Trace.load(trace_path).events) == 0, "must not record this path"
    finally:
        unpatch()


# -- real-SDK revival: .parse() with NO tools must revive the typed model ----
# (fakes above can't catch this; needs openai's real parse_chat_completion,
#  whose newer versions reject input_tools=None -> silent dict fallback.)


def test_revive_openai_parsed_no_tools_returns_typed_model():
    openai = pytest.importorskip("openai")  # noqa: F841
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: float

    # A recorded ChatCompletion whose assistant message is JSON for Weather.
    data = {
        "id": "chatcmpl-x", "object": "chat.completion", "created": 0,
        "model": "gpt-4o-2024-08-06",
        "choices": [{
            "index": 0, "finish_reason": "stop", "logprobs": None,
            "message": {"role": "assistant",
                        "content": '{"city": "London", "temp_c": 21.5}'},
        }],
    }
    # A tool-less parse: kwargs carry response_format but NO "tools" key.
    revived = _revive_openai_parsed(data, {"response_format": Weather})
    parsed = revived.choices[0].message.parsed
    assert isinstance(parsed, Weather), f"expected typed Weather, got {type(parsed)}"
    assert parsed == Weather(city="London", temp_c=21.5)


def test_real_sdk_with_raw_response_parse_replays_offline(tmp_path):
    """Real openai SDK, driven exactly as langchain_openai does for structured
    output in chat-completions mode:

        raw = client.chat.completions.with_raw_response.parse(**payload)
        parsed = raw.parse()

    Record live against an httpx.MockTransport, then replay with the transport
    POISONED to raise on any socket. Replay must return the typed pydantic model
    and touch the network zero times -- the LangGraph ReAct crash was this path
    returning a bare dict (no `.parse()`) offline."""
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: int

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        body = {
            "id": "cmpl-1", "object": "chat.completion", "created": 0,
            "model": "gpt-4o-2024-08-06",
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                         "message": {"role": "assistant",
                                     "content": '{"city": "Tokyo", "temp_c": 9}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return httpx.Response(200, json=body)

    def build_client():
        return openai.OpenAI(
            api_key="sk-test", base_url="https://mock.test/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    def call_like_langchain(client):
        raw = client.chat.completions.with_raw_response.parse(
            model="gpt-4o",
            messages=[{"role": "user", "content": "weather in Tokyo?"}],
            response_format=Weather,
        )
        return raw.parse()

    path = tmp_path / "raw_parse.rewind"
    unpatch = patch_openai()
    try:
        with rewind.record(path):
            rec = call_like_langchain(build_client())
        assert isinstance(rec.choices[0].message.parsed, Weather)
        assert rec.choices[0].message.parsed == Weather(city="Tokyo", temp_c=9)

        poison["on"] = True  # any network attempt now raises
        with rewind.replay(path):
            rep = call_like_langchain(build_client())  # must not go live, must not crash
        parsed = rep.choices[0].message.parsed
        assert isinstance(parsed, Weather), f"replay lost the typed model: {type(parsed)}"
        assert parsed == Weather(city="Tokyo", temp_c=9)
    finally:
        unpatch()


def test_revive_openai_parsed_with_tools_still_typed():
    pytest.importorskip("openai")
    pydantic = pytest.importorskip("pydantic")

    class Weather(pydantic.BaseModel):
        city: str
        temp_c: float

    data = {
        "id": "chatcmpl-y", "object": "chat.completion", "created": 0,
        "model": "gpt-4o-2024-08-06",
        "choices": [{
            "index": 0, "finish_reason": "stop", "logprobs": None,
            "message": {"role": "assistant",
                        "content": '{"city": "Paris", "temp_c": 30.0}'},
        }],
    }
    revived = _revive_openai_parsed(
        data, {"response_format": Weather, "tools": []}
    )
    assert isinstance(revived.choices[0].message.parsed, Weather)


# -- streaming tool-call chunks must keep sparse set-fields (SDK accumulator) --


def test_stream_chunk_serialization_preserves_sparse_set_fields():
    """A streamed tool-call delta that only sets `arguments` must round-trip
    WITHOUT marking type/id/name as set. Otherwise the SDK's stream accumulator
    re-injects type=None over the accumulated 'function' and crashes
    (assert new_tool.type == 'function')."""
    pytest.importorskip("openai")
    from openai.types.chat import ChatCompletionChunk

    from rewind.integrations import _dump_chunk

    # 2nd chunk of a streamed tool call: only function.arguments is present.
    raw = {
        "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {
            "tool_calls": [{"index": 0, "function": {"arguments": '{"q":'}}]}}],
    }
    chunk = ChatCompletionChunk.model_validate(raw)
    revived = ChatCompletionChunk.model_validate(_dump_chunk(chunk))
    tc = revived.choices[0].delta.tool_calls[0]
    assert "type" not in tc.model_fields_set, sorted(tc.model_fields_set)
    assert "id" not in tc.model_fields_set, sorted(tc.model_fields_set)
    # to_dict() is exclude_unset -> must not inject a null type/id/name
    assert "type" not in tc.to_dict(), tc.to_dict()
