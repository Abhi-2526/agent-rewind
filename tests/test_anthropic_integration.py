"""patch_anthropic(): record/replay the Anthropic Messages API against a
fake `anthropic` SDK module ($0, no network). Mirrors test_integrations.py.

Real `anthropic` isn't installed here, so `_revive_anthropic*` degrade to the
recorded dict (the documented best-effort behavior); round-trip equality is
asserted against the live `.model_dump()`.
"""

from __future__ import annotations

import asyncio
import sys
import types
import warnings

import pytest

import rewind
from rewind.integrations import patch_anthropic, patched

_RAW_EVENTS = [
    {"type": "message_start",
     "message": {"id": "msg_1", "type": "message", "role": "assistant",
                 "model": "claude-sonnet-4-6", "content": [],
                 "usage": {"input_tokens": 10, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "text_delta", "text": "he"}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "text_delta", "text": "llo"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
     "usage": {"output_tokens": 5}},
    {"type": "message_stop"},
]

_FINAL_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant",
    "model": "claude-sonnet-4-6", "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


class _Msg:
    """Stand-in for anthropic.types.Message (pydantic-ish: has model_dump)."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def model_dump(self) -> dict:
        return dict(self._data)


def _message(model: str) -> _Msg:
    d = dict(_FINAL_MESSAGE)
    d["model"] = model
    return _Msg(d)


class _FakeRawResponse:
    """Stand-in for the Anthropic SDK's LegacyAPIResponse (with_raw_response)."""

    def __init__(self, parsed):
        self._parsed = parsed

    def parse(self):
        return self._parsed


def _raw_header(kw):
    return (kw.get("extra_headers") or {}).get("X-Stainless-Raw-Response")


# Stands in for the raw SSE context manager with_streaming_response.create()
# returns -- rewind can't record it and must pass it straight through.
_STREAMING_RAW_SENTINEL = object()


class _MessageStream:
    """Single-pass stand-in for anthropic MessageStream (SSE-backed): the raw
    event iterator is consumed once, shared by iteration/text_stream/
    get_final_message, exactly like the real SDK."""

    def __init__(self) -> None:
        self.closed = False
        self._events = iter([dict(e) for e in _RAW_EVENTS])

    def __iter__(self):
        return self._events  # single-pass

    @property
    def text_stream(self):
        for e in self:
            if e["type"] == "content_block_delta" and e["delta"].get("type") == "text_delta":
                yield e["delta"]["text"]

    def get_final_message(self) -> _Msg:
        for _ in self:  # drain the rest, like until_done()
            pass
        return _Msg(dict(_FINAL_MESSAGE))

    def get_final_text(self) -> str:
        for _ in self:
            pass
        return "hello"

    def close(self) -> None:
        self.closed = True


class _StreamManager:
    def __init__(self) -> None:
        self._s = _MessageStream()

    def __enter__(self) -> _MessageStream:
        return self._s

    def __exit__(self, *exc) -> None:
        self._s.close()


class _AsyncMessageStream:
    def __init__(self) -> None:
        self.closed = False
        self._events = iter([dict(e) for e in _RAW_EVENTS])

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration from None

    def __aiter__(self):
        return self

    @property
    def text_stream(self):
        async def gen():
            async for e in self:
                if e["type"] == "content_block_delta" and e["delta"].get("type") == "text_delta":
                    yield e["delta"]["text"]
        return gen()

    async def get_final_message(self) -> _Msg:
        async for _ in self:
            pass
        return _Msg(dict(_FINAL_MESSAGE))

    async def get_final_text(self) -> str:
        async for _ in self:
            pass
        return "hello"

    async def close(self) -> None:
        self.closed = True


class _AsyncStreamManager:
    def __init__(self) -> None:
        self._s = _AsyncMessageStream()

    async def __aenter__(self) -> _AsyncMessageStream:
        return self._s

    async def __aexit__(self, *exc) -> None:
        await self._s.close()


@pytest.fixture
def fake_anthropic(monkeypatch):
    mod = types.ModuleType("anthropic")

    class Messages:
        live_calls = 0

        def create(self, *, model, messages, max_tokens=1024, stream=False, **kw):
            Messages.live_calls += 1
            if stream:
                def gen():
                    for e in _RAW_EVENTS:
                        yield dict(e)
                return gen()
            hdr = _raw_header(kw)
            if hdr == "stream":  # with_streaming_response.create: raw SSE ctx mgr
                return _STREAMING_RAW_SENTINEL
            msg = _message(model)
            return _FakeRawResponse(msg) if hdr == "true" else msg

        def stream(self, *, model, messages, max_tokens=1024, **kw):
            Messages.live_calls += 1
            return _StreamManager()

    class AsyncMessages:
        live_calls = 0

        async def create(self, *, model, messages, max_tokens=1024, stream=False, **kw):
            AsyncMessages.live_calls += 1
            if stream:
                async def gen():
                    for e in _RAW_EVENTS:
                        yield dict(e)
                return gen()
            hdr = _raw_header(kw)
            if hdr == "stream":
                return _STREAMING_RAW_SENTINEL
            msg = _message(model)
            return _FakeRawResponse(msg) if hdr == "true" else msg

        def stream(self, *, model, messages, max_tokens=1024, **kw):
            AsyncMessages.live_calls += 1
            return _AsyncStreamManager()

    messages_mod = types.ModuleType("anthropic.resources.messages")
    messages_mod.Messages = Messages
    messages_mod.AsyncMessages = AsyncMessages
    resources_mod = types.ModuleType("anthropic.resources")
    resources_mod.messages = messages_mod
    mod.resources = resources_mod
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    # Neutralize anthropic.types so `_revive_anthropic`'s `from anthropic.types
    # import Message` degrades to the recorded dict (this file's premise). Without
    # this, a *real* anthropic imported earlier in the session (e.g. by the
    # real-SDK test below) leaves anthropic.types cached, and revival would return
    # a real Message that breaks these tests' `== .model_dump()` asserts.
    monkeypatch.setitem(sys.modules, "anthropic.types", types.ModuleType("anthropic.types"))
    return mod


# -- layer 1: create (sync + async), non-stream + stream=True ---------------


def test_patch_anthropic_create_records_and_replays(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            out = client.create(model="claude-sonnet-4-6", messages=[{"role": "user", "content": "hi"}])
        assert out.model_dump()["content"][0]["text"] == "hello"

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].kind == "llm"
        assert tr.events[0].name == "anthropic.messages.create"

        before = Messages.live_calls
        with rewind.replay(trace_path):
            out2 = client.create(model="claude-sonnet-4-6", messages=[{"role": "user", "content": "hi"}])
        assert out2 == out.model_dump()  # revived to dict (no real anthropic installed)
        assert Messages.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_anthropic_async_create_roundtrip(fake_anthropic, trace_path):
    AsyncMessages = fake_anthropic.resources.messages.AsyncMessages
    unpatch = patch_anthropic()
    try:
        client = AsyncMessages()
        with rewind.record(trace_path):
            out = asyncio.run(client.create(model="claude-sonnet-4-6", messages=[]))
        before = AsyncMessages.live_calls
        with rewind.replay(trace_path):
            out2 = asyncio.run(client.create(model="claude-sonnet-4-6", messages=[]))
        assert out2 == out.model_dump()
        assert AsyncMessages.live_calls == before
    finally:
        unpatch()


_RAW = {"extra_headers": {"X-Stainless-Raw-Response": "true"}}


def test_patch_anthropic_with_raw_response_create_roundtrip(fake_anthropic, trace_path):
    """`messages.with_raw_response.create()` (same LangChain-style raw wrapper as
    openai; anthropic is also Stainless-generated with the same header): live
    returns the genuine raw object; replay serves a RawResponseShim whose
    .parse() matches -- not a bare dict that has no .parse()."""
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            live = client.create(model="claude-sonnet-4-6", messages=[], **_RAW)
        assert isinstance(live, _FakeRawResponse), "live must get the real raw object"
        parsed = live.parse()

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].response == parsed.model_dump(), "the *parsed* message is recorded"

        before = Messages.live_calls
        with rewind.replay(trace_path):
            shim = client.create(model="claude-sonnet-4-6", messages=[], **_RAW)
        got = shim.parse()  # must not raise AttributeError offline
        got = got if isinstance(got, dict) else got.model_dump()
        assert got == parsed.model_dump()
        assert Messages.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_anthropic_async_with_raw_response_create_roundtrip(fake_anthropic, trace_path):
    AsyncMessages = fake_anthropic.resources.messages.AsyncMessages
    unpatch = patch_anthropic()
    try:
        client = AsyncMessages()
        with rewind.record(trace_path):
            live = asyncio.run(client.create(model="claude-sonnet-4-6", messages=[], **_RAW))
        assert isinstance(live, _FakeRawResponse)

        before = AsyncMessages.live_calls
        with rewind.replay(trace_path):
            shim = asyncio.run(client.create(model="claude-sonnet-4-6", messages=[], **_RAW))
        got = shim.parse()
        got = got if isinstance(got, dict) else got.model_dump()
        assert got == live.parse().model_dump()
        assert AsyncMessages.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_anthropic_with_streaming_response_passes_through_with_warning(fake_anthropic, trace_path):
    """`with_streaming_response.create()` sets the 'stream' raw header and returns
    a raw SSE context manager rewind can't record -- it must pass through
    untouched, unrecorded, with a warning, like the openai create patch."""
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with rewind.record(trace_path):
                out = client.create(
                    model="claude-sonnet-4-6", messages=[],
                    extra_headers={"X-Stainless-Raw-Response": "stream"},
                )
        assert out is _STREAMING_RAW_SENTINEL, "must pass the raw SSE object through untouched"
        assert any("stream" in str(w.message).lower() for w in caught), "must warn"
        assert len(rewind.Trace.load(trace_path).events) == 0, "must not record this path"
    finally:
        unpatch()


def test_real_anthropic_with_raw_response_create_replays_offline(tmp_path):
    """Real anthropic SDK: `messages.with_raw_response.create(**payload).parse()`.
    Record live against httpx.MockTransport, then replay with the transport
    POISONED. Replay must return a typed Message and touch the network zero
    times -- the same raw-response gap that crashed openai/LangGraph offline."""
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        body = {
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return httpx.Response(200, json=body)

    def build_client():
        return anthropic.Anthropic(
            api_key="sk-test", base_url="https://mock.test",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    def call_like_langchain(client):
        raw = client.messages.with_raw_response.create(
            model="claude-3-5-sonnet-20241022", max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
        )
        return raw.parse()

    path = tmp_path / "raw_anthropic.rewind"
    unpatch = patch_anthropic()
    try:
        with rewind.record(path):
            rec = call_like_langchain(build_client())
        assert rec.content[0].text == "hello"

        poison["on"] = True
        with rewind.replay(path):
            rep = call_like_langchain(build_client())  # must not go live / crash
        text = rep.content[0].text if not isinstance(rep, dict) else rep["content"][0]["text"]
        assert text == "hello"
    finally:
        unpatch()


def test_real_anthropic_beta_messages_create_replays_offline(tmp_path):
    """Real anthropic SDK: `client.beta.messages.create(...)` -- the beta
    Messages namespace pydantic-ai and other frameworks call BY DEFAULT. It
    reaches the network on a path separate from `messages.create`; before the
    beta patch it recorded ZERO events and every replay went live (a Claude
    agent could not be replayed offline at all). Record live against a
    MockTransport, then replay POISONED: must record events, replay a typed
    BetaMessage, and touch the network zero times. Skips on anthropic SDKs that
    predate the beta namespace."""
    pytest.importorskip("anthropic")
    pytest.importorskip("anthropic.resources.beta.messages")
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        if poison["on"]:
            raise AssertionError("LIVE network during replay")
        body = {
            "id": "msg_b", "type": "message", "role": "assistant",
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": "beta hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 7, "output_tokens": 3},
        }
        return httpx.Response(200, json=body)

    def build_client():
        return anthropic.Anthropic(
            api_key="sk-test", base_url="https://mock.test",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    def call(client):
        return client.beta.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
        )

    path = tmp_path / "beta_anthropic.rewind"
    unpatch = patch_anthropic()
    try:
        with rewind.record(path):
            rec = call(build_client())
        assert rec.content[0].text == "beta hello"
        trace = rewind.Trace.load(str(path))
        assert len(trace.events) == 1, "beta.messages.create must be recorded"
        assert trace.events[0].name == "anthropic.beta.messages.create"

        poison["on"] = True
        with rewind.replay(path):
            rep = call(build_client())  # must not go live
        assert not isinstance(rep, dict), "replay must revive a typed BetaMessage, not a dict"
        assert rep.content[0].text == "beta hello"
        assert rep.usage.input_tokens == 7
    finally:
        unpatch()


def test_patch_anthropic_passthrough_without_session(fake_anthropic):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        out = Messages().create(model="claude-sonnet-4-6", messages=[])
        assert out.model_dump()["stop_reason"] == "end_turn"
        assert Messages.live_calls == 1
    finally:
        unpatch()


def test_patch_anthropic_strips_notgiven_sentinels(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages

    class NotGiven:
        pass

    unpatch = patch_anthropic()
    try:
        with rewind.record(trace_path):
            Messages().create(model="claude-sonnet-4-6", messages=[], metadata=NotGiven())
        tr = rewind.Trace.load(trace_path)
        assert "metadata" not in tr.events[0].request["kwargs"]
        assert tr.events[0].request["kwargs"]["model"] == "claude-sonnet-4-6"
    finally:
        unpatch()


def test_patch_anthropic_create_stream_roundtrip(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            live = list(client.create(model="claude-sonnet-4-6", messages=[], stream=True))
        assert [e["type"] for e in live] == [e["type"] for e in _RAW_EVENTS]

        before = Messages.live_calls
        with rewind.replay(trace_path):
            replayed = list(client.create(model="claude-sonnet-4-6", messages=[], stream=True))
        assert replayed == live
        assert Messages.live_calls == before
    finally:
        unpatch()


def test_patch_anthropic_async_create_stream_roundtrip(fake_anthropic, trace_path):
    AsyncMessages = fake_anthropic.resources.messages.AsyncMessages
    unpatch = patch_anthropic()
    try:
        client = AsyncMessages()

        async def consume():
            stream = await client.create(model="claude-sonnet-4-6", messages=[], stream=True)
            return [c async for c in stream]

        with rewind.record(trace_path):
            live = asyncio.run(consume())
        before = AsyncMessages.live_calls
        with rewind.replay(trace_path):
            replayed = asyncio.run(consume())
        assert replayed == live
        assert AsyncMessages.live_calls == before
    finally:
        unpatch()


def test_patch_anthropic_in_auto_patch_and_exported(fake_anthropic):
    assert hasattr(rewind, "patch_anthropic")
    assert "patch_anthropic" in rewind.__all__
    Messages = fake_anthropic.resources.messages.Messages
    with patched("anthropic"):
        assert getattr(Messages.create, "__rewind_patched__", False)
    assert not getattr(Messages.create, "__rewind_patched__", False)


def test_patch_anthropic_refcount_reversible(fake_anthropic):
    Messages = fake_anthropic.resources.messages.Messages
    u1 = patch_anthropic()
    u2 = patch_anthropic()
    try:
        u1()
        assert getattr(Messages.create, "__rewind_patched__", False), (
            "first unpatch must not disable interception for the 2nd consumer"
        )
        u2()
        assert not getattr(Messages.create, "__rewind_patched__", False)
    finally:
        u1()
        u2()


# -- layer 2: messages.stream() context-manager helper ----------------------


def test_patch_anthropic_messages_stream_text_and_final(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                text = "".join(s.text_stream)
                final = s.get_final_message()
        assert text == "hello"
        assert final.model_dump()["content"][0]["text"] == "hello"

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].name == "anthropic.messages.stream"

        before = Messages.live_calls
        with rewind.replay(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                rtext = "".join(s.text_stream)
                rfinal = s.get_final_message()
        assert rtext == "hello"
        assert rfinal == final.model_dump()  # revived to dict (no real anthropic)
        assert Messages.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_anthropic_messages_stream_get_final_only(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                final = s.get_final_message()  # no text_stream iteration
        assert final.model_dump()["stop_reason"] == "end_turn"

        with rewind.replay(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                rfinal = s.get_final_message()
        assert rfinal == final.model_dump()
    finally:
        unpatch()


def test_patch_anthropic_async_messages_stream_roundtrip(fake_anthropic, trace_path):
    AsyncMessages = fake_anthropic.resources.messages.AsyncMessages
    unpatch = patch_anthropic()
    try:
        client = AsyncMessages()

        async def run():
            async with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                text = "".join([t async for t in s.text_stream])
                final = await s.get_final_message()
            return text, final

        with rewind.record(trace_path):
            text, final = asyncio.run(run())
        assert text == "hello"

        before = AsyncMessages.live_calls
        with rewind.replay(trace_path):
            rtext, rfinal = asyncio.run(run())
        assert rtext == "hello"
        assert rfinal == final.model_dump()
        assert AsyncMessages.live_calls == before
    finally:
        unpatch()


def test_patch_anthropic_messages_stream_abort_records_partial(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                for chunk in s.text_stream:
                    break  # consume only the first text delta, then abort

        # Replay: the truncated text is served, but the final is unavailable.
        with rewind.replay(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                rtext = "".join(s.text_stream)
                with pytest.raises(Exception):
                    s.get_final_message()
        assert rtext == "he"  # only the first consumed delta
    finally:
        unpatch()


def test_patch_anthropic_stream_event_name_distinct(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            client.create(model="claude-sonnet-4-6", messages=[])
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                s.get_final_message()
        tr = rewind.Trace.load(trace_path)
        names = [e.name for e in tr.events]
        assert names == ["anthropic.messages.create", "anthropic.messages.stream"]
    finally:
        unpatch()


# -- review finding: messages.stream().get_final_text() round-trips ---------


def test_patch_anthropic_messages_stream_get_final_text(fake_anthropic, trace_path):
    Messages = fake_anthropic.resources.messages.Messages
    unpatch = patch_anthropic()
    try:
        client = Messages()
        with rewind.record(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                text = s.get_final_text()
        assert text == "hello"

        with rewind.replay(trace_path):
            with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                rtext = s.get_final_text()  # must not raise AttributeError
        assert rtext == "hello"
    finally:
        unpatch()


def test_patch_anthropic_async_messages_stream_get_final_text(fake_anthropic, trace_path):
    AsyncMessages = fake_anthropic.resources.messages.AsyncMessages
    unpatch = patch_anthropic()
    try:
        client = AsyncMessages()

        async def run():
            async with client.stream(model="claude-sonnet-4-6", messages=[]) as s:
                return await s.get_final_text()

        with rewind.record(trace_path):
            text = asyncio.run(run())
        assert text == "hello"
        with rewind.replay(trace_path):
            rtext = asyncio.run(run())
        assert rtext == "hello"
    finally:
        unpatch()
