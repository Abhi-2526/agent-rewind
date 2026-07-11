"""The provider-surface factory: a new provider integration is a descriptor
plus an installer, exercised here over a FAKE SDK (no network, no real SDK).

This pins the factory's shared ladder (streaming-raw guard -> raw detection ->
stream branch -> raw branch -> plain branch) independently of any provider
package -- the contract a future `patch_gemini()` would be built on. The
"integration" below is ~25 lines: two descriptors and two installs.
"""

from __future__ import annotations

import asyncio

import pytest

import rewind
from rewind.integrations import (
    RawResponseShim,
    _install_patch,
    _build_async_wrapper,
    _build_sync_wrapper,
    _Surface,
)


class FakeProviderError(Exception):
    """Requires a live response to construct -- like real provider errors."""

    def __init__(self, message: str, *, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(message)


class FakeResponse:
    def __init__(self, data: dict) -> None:
        self._data = data
        self.text = data.get("text")

    def model_dump(self) -> dict:
        return dict(self._data)


class FakeChunk:
    def __init__(self, data: dict) -> None:
        self._data = data
        self.delta = data.get("delta")

    def model_dump(self) -> dict:
        return dict(self._data)


class RevivedResponse:
    """What OUR revive turns a recorded dict back into on replay."""

    def __init__(self, data: dict) -> None:
        self.text = data.get("text")
        self.model = data.get("model")


class _FakeRaw:
    def __init__(self, parsed: FakeResponse) -> None:
        self._parsed = parsed
        self.status_code = 200

    def parse(self) -> FakeResponse:
        return self._parsed


class FakeCompletions:
    """A minimal Stainless-shaped resource: create() returns a response object,
    an iterator when stream=True, and a raw wrapper under with_raw_response
    (modelled by the X-Stainless-Raw-Response header, like the real SDKs)."""

    live_calls = 0
    fail_stream_after: "int | None" = None  # raise after N chunks

    def create(self, **kwargs):
        FakeCompletions.live_calls += 1
        if kwargs.get("stream"):
            fail_after = FakeCompletions.fail_stream_after

            def gen():
                for i, delta in enumerate(("he", "llo")):
                    if fail_after is not None and i >= fail_after:
                        raise FakeProviderError("stream died", status_code=502)
                    yield FakeChunk({"delta": delta})

            return gen()
        resp = FakeResponse({"model": kwargs.get("model"), "text": "live-answer"})
        if (kwargs.get("extra_headers") or {}).get("X-Stainless-Raw-Response") == "true":
            return _FakeRaw(resp)
        return resp


class AsyncFakeCompletions:
    def __init__(self) -> None:
        self._sync = FakeCompletions()

    async def create(self, **kwargs):
        result = self._sync.create(**kwargs)
        if kwargs.get("stream"):
            sync_gen = result

            async def agen():
                for c in sync_gen:
                    yield c

            return agen()
        return result


# -- the entire "provider integration", descriptor-style ----------------------

SURFACE = _Surface(
    event_name="fakeprov.completions.create",
    revive=lambda d, kw: RevivedResponse(d) if isinstance(d, dict) else d,
    revive_chunk=lambda c: c,  # replayed chunks stay dicts
    dump_raw=lambda r: r.model_dump(),
)


def patch_fakeprov():
    undos = [
        _install_patch(
            FakeCompletions, "create",
            lambda orig: _build_sync_wrapper(orig, SURFACE),
        ),
        _install_patch(
            AsyncFakeCompletions, "create",
            lambda orig: _build_async_wrapper(orig, SURFACE),
        ),
    ]

    def unpatch():
        for undo in reversed(undos):
            undo()

    return unpatch


@pytest.fixture
def patched():
    FakeCompletions.live_calls = 0
    FakeCompletions.fail_stream_after = None
    unpatch = patch_fakeprov()
    try:
        yield
    finally:
        unpatch()


def test_plain_roundtrip_and_revive(patched, tmp_path):
    """Record returns the live object; replay revives via the descriptor's
    revive() -- and never touches the live SDK."""
    path = tmp_path / "t.rewind"
    client = FakeCompletions()

    with rewind.record(path):
        live = client.create(model="fake-1", prompt="hi")
    assert isinstance(live, FakeResponse) and live.text == "live-answer"

    calls_before = FakeCompletions.live_calls
    with rewind.replay(path):
        replayed = client.create(model="fake-1", prompt="hi")
    assert isinstance(replayed, RevivedResponse)
    assert replayed.text == "live-answer"
    assert FakeCompletions.live_calls == calls_before  # fully offline

    ev = rewind.Trace.load(path).events[0]
    assert ev.kind == "llm" and ev.name == "fakeprov.completions.create"


def test_stream_roundtrip_lazy_and_offline(patched, tmp_path):
    path = tmp_path / "s.rewind"
    client = FakeCompletions()

    with rewind.record(path):
        chunks = [c.delta for c in client.create(model="fake-1", stream=True)]
    assert chunks == ["he", "llo"]

    calls_before = FakeCompletions.live_calls
    with rewind.replay(path):
        replayed = [c["delta"] for c in client.create(model="fake-1", stream=True)]
    assert replayed == ["he", "llo"]
    assert FakeCompletions.live_calls == calls_before


def test_stream_mid_error_replays_as_original_class(patched, tmp_path):
    """The F-series mid-stream contract, THROUGH the factory: the replayed
    error is catchable as the provider class, with the real step."""
    path = tmp_path / "e.rewind"
    client = FakeCompletions()
    FakeCompletions.fail_stream_after = 1

    got = []
    with rewind.record(path):
        with pytest.raises(FakeProviderError):
            for c in client.create(model="fake-1", stream=True):
                got.append(c.delta)
    assert got == ["he"]

    FakeCompletions.fail_stream_after = None
    with rewind.replay(path):
        replayed = []
        with pytest.raises(FakeProviderError) as ei:
            for c in client.create(model="fake-1", stream=True):
                replayed.append(c["delta"])
    assert replayed == ["he"]
    assert isinstance(ei.value, rewind.ReplayedError)
    assert ei.value.step == 0
    assert ei.value.status_code == 502


def test_raw_path_records_parsed_and_serves_shim(patched, tmp_path):
    path = tmp_path / "r.rewind"
    client = FakeCompletions()
    raw_kwargs = {"model": "fake-1",
                  "extra_headers": {"X-Stainless-Raw-Response": "true"}}

    with rewind.record(path):
        raw = client.create(**raw_kwargs)
    assert isinstance(raw, _FakeRaw)  # live: the genuine raw wrapper

    with rewind.replay(path):
        shim = client.create(**raw_kwargs)
    assert isinstance(shim, RawResponseShim)
    parsed = shim.parse()
    assert isinstance(parsed, RevivedResponse) and parsed.text == "live-answer"


def test_async_wrapper_roundtrip(patched, tmp_path):
    path = tmp_path / "a.rewind"
    client = AsyncFakeCompletions()

    async def run_stream():
        out = []
        stream = await client.create(model="fake-1", stream=True)
        async for c in stream:
            out.append(c.delta if hasattr(c, "delta") else c["delta"])
        return out

    with rewind.record(path):
        assert asyncio.run(run_stream()) == ["he", "llo"]
        plain = asyncio.run(client.create(model="fake-1", prompt="hi"))
        assert isinstance(plain, FakeResponse)

    # The async fake delegates to the (also patched) sync class -- a nested
    # patched-provider call, litellm-over-openai style. The re-entrancy guard
    # must record each logical call exactly ONCE (stream and non-stream alike).
    assert len(rewind.Trace.load(path)) == 2

    calls_before = FakeCompletions.live_calls
    with rewind.replay(path):
        assert asyncio.run(run_stream()) == ["he", "llo"]
        replayed = asyncio.run(client.create(model="fake-1", prompt="hi"))
    assert isinstance(replayed, RevivedResponse)
    assert FakeCompletions.live_calls == calls_before


def test_no_session_is_transparent_passthrough_and_unpatch_restores(tmp_path):
    original = FakeCompletions.create
    unpatch = patch_fakeprov()
    try:
        FakeCompletions.live_calls = 0
        out = FakeCompletions().create(model="fake-1")
        assert isinstance(out, FakeResponse)  # no session: untouched behavior
        assert FakeCompletions.live_calls == 1
    finally:
        unpatch()
    assert FakeCompletions.create is original


def test_stream_method_surface_records_and_replays(tmp_path):
    """`stream_method=True` marks INHERENTLY-streaming methods (mistral
    chat.stream, cohere chat_stream, gemini generate_content_stream): the call
    IS the stream, with no stream=True kwarg. The ladder must take the stream
    branch unconditionally for such surfaces."""
    from rewind.integrations import _build_sync_wrapper, _install_patch, _Surface

    class StreamOnly:
        live_calls = 0

        def stream(self, **kwargs):
            StreamOnly.live_calls += 1

            def gen():
                yield FakeChunk({"delta": "he"})
                yield FakeChunk({"delta": "llo"})

            return gen()

    surface = _Surface(
        event_name="fakeprov.chat.stream",
        revive=lambda d, kw: d,
        revive_chunk=lambda c: c,
        stream_method=True,   # no stream kwarg anywhere
        has_raw=False,
    )
    undo = _install_patch(
        StreamOnly, "stream", lambda orig: _build_sync_wrapper(orig, surface)
    )
    try:
        path = tmp_path / "sm.rewind"
        client = StreamOnly()
        with rewind.record(path):
            live = [c.delta for c in client.stream(model="fake-1")]
        assert live == ["he", "llo"]
        ev = rewind.Trace.load(path).events[0]
        assert "__rewind_stream__" in ev.response, "must record AS a stream"

        calls = StreamOnly.live_calls
        with rewind.replay(path, require_full_consumption=True):
            replayed = [c["delta"] for c in client.stream(model="fake-1")]
        assert replayed == ["he", "llo"]
        assert StreamOnly.live_calls == calls  # offline
    finally:
        undo()
