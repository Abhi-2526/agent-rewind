"""Provider auto-patching, tested against fake SDK modules ($0, no network)."""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

import rewind
from conftest import shadow_module
from rewind.integrations import auto_patch, patch_litellm, patch_openai, patched

_CHUNKS = [
    {"choices": [{"delta": {"content": "he"}}]},
    {"choices": [{"delta": {"content": "llo"}}]},
]


def _is_raw(kwargs):
    return (kwargs.get("extra_headers") or {}).get("X-Stainless-Raw-Response") == "true"


class _FakeRawResponse:
    """Stand-in for the SDK's LegacyAPIResponse (not JSON-serializable)."""

    def __init__(self, parsed):
        self._parsed = parsed

    def parse(self):
        return self._parsed


@pytest.fixture
def fake_openai(monkeypatch):
    """A stand-in for the openai>=1.x SDK's resource layout (sync + async)."""
    mod = types.ModuleType("openai")

    class Completions:
        live_calls = 0
        chunks_served = 0  # incremented as the stub stream is PULLED

        def create(self, *args, **kwargs):
            Completions.live_calls += 1
            if kwargs.get("stream"):

                def gen():
                    for c in _CHUNKS:
                        Completions.chunks_served += 1
                        yield dict(c)

                return gen()
            resp = {"choices": [{"message": {"content": "hello"}}]}
            return _FakeRawResponse(resp) if _is_raw(kwargs) else resp

    class AsyncCompletions:
        live_calls = 0
        chunks_served = 0

        async def create(self, *args, **kwargs):
            AsyncCompletions.live_calls += 1
            if kwargs.get("stream"):

                async def gen():
                    for c in _CHUNKS:
                        AsyncCompletions.chunks_served += 1
                        yield dict(c)

                return gen()
            resp = {"choices": [{"message": {"content": "hello"}}]}
            return _FakeRawResponse(resp) if _is_raw(kwargs) else resp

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


@pytest.fixture
def fake_litellm(monkeypatch):
    mod = types.ModuleType("litellm")
    state = {"live": 0, "alive": 0}

    def completion(**kwargs):
        state["live"] += 1
        if kwargs.get("stream"):
            return iter(list(_CHUNKS))
        return {"content": "hi"}

    async def acompletion(**kwargs):
        state["alive"] += 1
        if kwargs.get("stream"):

            async def gen():
                for c in _CHUNKS:
                    yield dict(c)

            return gen()
        return {"content": "hi"}

    mod.completion = completion
    mod.acompletion = acompletion
    mod._state = state
    shadow_module(monkeypatch, "litellm", mod)
    return mod


def test_patch_openai_records_and_replays(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            out = client.create(model="gpt-x", messages=[{"role": "user", "content": "hi"}])
        assert out["choices"][0]["message"]["content"] == "hello"

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].kind == "llm"
        assert tr.events[0].name == "openai.chat.completions.create"

        before = Completions.live_calls
        with rewind.replay(trace_path):
            out2 = client.create(model="gpt-x", messages=[{"role": "user", "content": "hi"}])
        assert out2 == out
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_passthrough_without_session(fake_openai):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        # No active session: patched SDK behaves exactly like the original.
        assert Completions().create(model="m")["choices"]
        assert Completions.live_calls == 1
    finally:
        unpatch()


def test_patch_is_idempotent_and_reversible(fake_openai):
    Completions = fake_openai.resources.chat.completions.Completions
    original = Completions.create
    u1 = patch_openai()
    u2 = patch_openai()  # second patch is a no-op
    u2()
    assert getattr(Completions.create, "__rewind_patched__", False), (
        "undoing the no-op must not unpatch"
    )
    u1()
    assert Completions.create is original


def test_patched_context_manager_litellm(fake_litellm, trace_path):
    with patched("litellm"):
        with rewind.record(trace_path):
            fake_litellm.completion(model="m", messages=[])
        with rewind.replay(trace_path):
            out = fake_litellm.completion(model="m", messages=[])
    assert out == {"content": "hi"}
    assert fake_litellm._state["live"] == 1, "replay call must not go live"
    assert not getattr(fake_litellm.completion, "__rewind_patched__", False), (
        "context exit must restore the original"
    )


def test_patch_openai_async_records_and_replays(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()
        with rewind.record(trace_path):
            out = asyncio.run(client.create(model="gpt-x", messages=[]))
        assert out["choices"][0]["message"]["content"] == "hello"

        before = AsyncCompletions.live_calls
        with rewind.replay(trace_path):
            out2 = asyncio.run(client.create(model="gpt-x", messages=[]))
        assert out2 == out
        assert AsyncCompletions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_sync_stream_roundtrip(fake_openai, trace_path):
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            with client.create(model="m", stream=True) as stream:
                live_chunks = list(stream)
        assert live_chunks == _CHUNKS

        before = Completions.live_calls
        with rewind.replay(trace_path):
            replayed = list(client.create(model="m", stream=True))
        assert replayed == live_chunks
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_async_stream_roundtrip(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()

        async def consume():
            stream = await client.create(model="m", stream=True)
            return [c async for c in stream]

        with rewind.record(trace_path):
            live_chunks = asyncio.run(consume())
        assert live_chunks == _CHUNKS

        before = AsyncCompletions.live_calls
        with rewind.replay(trace_path):
            replayed = asyncio.run(consume())
        assert replayed == live_chunks
        assert AsyncCompletions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_litellm_acompletion_roundtrip(fake_litellm, trace_path):
    unpatch = patch_litellm()
    try:
        with rewind.record(trace_path):
            out = asyncio.run(fake_litellm.acompletion(model="m", messages=[]))
        assert out == {"content": "hi"}

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].name == "litellm.acompletion"

        with rewind.replay(trace_path):
            out2 = asyncio.run(fake_litellm.acompletion(model="m", messages=[]))
        assert out2 == out
        assert fake_litellm._state["alive"] == 1, "replay call must not go live"
    finally:
        unpatch()


def test_patch_litellm_stream_roundtrip(fake_litellm, trace_path):
    unpatch = patch_litellm()
    try:
        with rewind.record(trace_path):
            live_chunks = list(fake_litellm.completion(model="m", stream=True))
        with rewind.replay(trace_path):
            replayed = list(fake_litellm.completion(model="m", stream=True))
        assert replayed == live_chunks == _CHUNKS
        assert fake_litellm._state["live"] == 1, "replay call must not go live"
    finally:
        unpatch()


_RAW_HEADERS = {"extra_headers": {"X-Stainless-Raw-Response": "true"}}


def test_patch_openai_raw_response_roundtrip(fake_openai, trace_path):
    """LangChain-style `with_raw_response.create()`: live returns the genuine
    raw object; replay serves a shim whose .parse() matches, offline."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            live = client.create(model="m", messages=[], **_RAW_HEADERS)
        assert isinstance(live, _FakeRawResponse), "live must get the real raw object"
        parsed = live.parse()

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].response == parsed, "the *parsed* completion is recorded"

        before = Completions.live_calls
        with rewind.replay(trace_path):
            shim = client.create(model="m", messages=[], **_RAW_HEADERS)
        assert shim.parse() == parsed
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_async_raw_response_roundtrip(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()
        with rewind.record(trace_path):
            live = asyncio.run(client.create(model="m", messages=[], **_RAW_HEADERS))
        assert isinstance(live, _FakeRawResponse)

        before = AsyncCompletions.live_calls
        with rewind.replay(trace_path):
            shim = asyncio.run(client.create(model="m", messages=[], **_RAW_HEADERS))
        assert shim.parse() == live.parse()
        assert AsyncCompletions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_strips_sdk_sentinels(fake_openai, trace_path):
    """Omit/NotGiven sentinel kwargs (OpenAI Agents SDK passes these) must not
    reach the recorded request -- they aren't JSON-able and add noise."""

    class Omit:  # same class name the real SDK uses; matched by name
        pass

    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        with rewind.record(trace_path):
            Completions().create(model="m", messages=[], metadata=Omit())
        tr = rewind.Trace.load(trace_path)
        assert "metadata" not in tr.events[0].request["kwargs"]
        assert tr.events[0].request["kwargs"]["model"] == "m"
    finally:
        unpatch()


def test_unpatch_restores_async_targets(fake_openai, fake_litellm):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    a_orig = AsyncCompletions.create
    l_orig = fake_litellm.acompletion
    unpatch = auto_patch()
    assert AsyncCompletions.create is not a_orig
    assert fake_litellm.acompletion is not l_orig
    unpatch()
    assert AsyncCompletions.create is a_orig
    assert fake_litellm.acompletion is l_orig


def test_auto_patch_unknown_provider():
    with pytest.raises(ValueError, match="unknown provider"):
        auto_patch("gemini-nano")


def test_auto_patch_explicit_missing_sdk_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # force ImportError
    with pytest.raises(ImportError, match="litellm"):
        auto_patch("litellm")


def test_auto_patch_default_skips_missing_sdks(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "litellm", None)
    unpatch = auto_patch()  # nothing installed: no-op, no error
    unpatch()


def test_patch_openai_stream_is_lazy(fake_openai, trace_path):
    """Record must not consume chunks the caller hasn't pulled yet."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        with rewind.record(trace_path):
            stream = Completions().create(model="m", stream=True)
            assert Completions.chunks_served == 0, "no eager consumption"
            next(stream)
            assert Completions.chunks_served == 1, "exactly what was pulled"
            stream.close()
    finally:
        unpatch()


def test_patch_openai_stream_abort_records_partial(fake_openai, trace_path):
    """Aborting a stream records -- and replays -- only the consumed chunks."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            stream = client.create(model="m", stream=True)
            first = next(stream)
            stream.close()  # abort after one of two chunks

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.response["__rewind_stream__"] == [first]
        assert ev.response["__rewind_stream_truncated__"] is True

        before = Completions.live_calls
        with rewind.replay(trace_path):
            replayed = list(client.create(model="m", stream=True))
        assert replayed == [first], "replay serves exactly what the agent saw"
        assert Completions.live_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_openai_async_stream_abort_records_partial(fake_openai, trace_path):
    AsyncCompletions = fake_openai.resources.chat.completions.AsyncCompletions
    unpatch = patch_openai()
    try:
        client = AsyncCompletions()

        async def partial():
            stream = await client.create(model="m", stream=True)
            first = await stream.__anext__()
            await stream.close()
            return first

        with rewind.record(trace_path):
            first = asyncio.run(partial())

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.response["__rewind_stream__"] == [first]
        assert ev.response["__rewind_stream_truncated__"] is True

        async def consume_all():
            stream = await client.create(model="m", stream=True)
            return [c async for c in stream]

        with rewind.replay(trace_path):
            replayed = asyncio.run(consume_all())
        assert replayed == [first]
    finally:
        unpatch()


def test_patch_openai_abandoned_stream_finalized_at_session_close(
    fake_openai, trace_path
):
    """A stream never exhausted nor closed still lands in the trace."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        with rewind.record(trace_path):
            stream = Completions().create(model="m", stream=True)
            next(stream)  # consume one, then just walk away
        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.response["__rewind_stream__"] == [_CHUNKS[0]]
        assert ev.response["__rewind_stream_truncated__"] is True
        del stream
    finally:
        unpatch()


def test_raw_response_shim_http_surface():
    from rewind.integrations import RawResponseShim

    shim = RawResponseShim({"choices": [{"message": {"content": "hi"}}]})
    assert shim.parse()["choices"]
    assert shim.status_code == 200
    assert shim.headers["x-rewind-replayed"] == "true"
    assert b"choices" in shim.content and "choices" in shim.text
    assert shim.json()["choices"]
    with pytest.raises(AttributeError, match="replayed by rewind"):
        shim.http_response  # noqa: B018 -- attribute access is the test


def test_stream_flag_drift_gives_clear_error_not_keyerror(fake_openai, trace_path):
    """Recording a non-stream call then replaying a stream=True call under a
    drift-tolerant matcher must not crash with a bare KeyError; it must
    explain the stream/non-stream mismatch."""
    import warnings

    Completions = fake_openai.resources.chat.completions.Completions
    unpatch = patch_openai()
    try:
        client = Completions()
        with rewind.record(trace_path):
            client.create(model="m", messages=[])  # NON-stream

        # match="ordered" tolerates payload drift and serves by position, so
        # the non-stream recording is handed to the stream branch.
        with pytest.raises(rewind.RewindError) as exc:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with rewind.replay(trace_path, match="ordered"):
                    list(client.create(model="m", messages=[], stream=True))
        assert "stream" in str(exc.value).lower()
    finally:
        unpatch()


def test_overlapping_patch_consumers_are_refcounted(fake_openai, trace_path):
    """Two consumers patch; the first unpatch must NOT remove interception
    while the second is still active (otherwise its replay hits live)."""
    Completions = fake_openai.resources.chat.completions.Completions
    unpatch_a = patch_openai()
    unpatch_b = patch_openai()  # second overlapping consumer
    try:
        assert getattr(Completions.create, "__rewind_patched__", False)
        unpatch_a()  # first consumer done
        # still patched: consumer B relies on it
        assert getattr(Completions.create, "__rewind_patched__", False), (
            "first unpatch removed interception from a still-active consumer"
        )
        unpatch_b()  # last consumer done
        assert not getattr(Completions.create, "__rewind_patched__", False)
    finally:
        # idempotent extra calls must not raise or double-restore
        unpatch_a()
        unpatch_b()
