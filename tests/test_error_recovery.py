"""A recorded provider error must replay as an exception that is catchable as
the ORIGINAL provider class -- not only as rewind.ReplayedError -- so an agent's
`except ProviderError: retry()` recovery path reproduces identically offline.

Errors that PROPAGATE (crash the run) already replayed faithfully; the gap this
covers is errors the agent RECOVERS from. See errors.make_replayed_error.
"""

from __future__ import annotations

import pytest

import rewind
from rewind.errors import ReplayedError, make_replayed_error


class FakeProviderError(Exception):
    """Stand-in for openai.APIStatusError / anthropic.APIStatusError: it is built
    from a live HTTP response, so it CANNOT be reconstructed by calling __init__
    at replay time (no response object exists offline). Counts constructions to
    prove replay never calls __init__."""

    constructions = 0

    def __init__(self, message: str, *, status_code: int, response: object) -> None:
        FakeProviderError.constructions += 1
        if response is None:  # the exact reason we can't call __init__ on replay
            raise ValueError("FakeProviderError requires a live response object")
        self.status_code = status_code
        self.response = response
        super().__init__(message)


def _record_error(trace_path, exc):
    """Record one llm call that raises `exc`; return the (reusable) llm fn."""
    seen = {"n": 0}

    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        seen["n"] += 1
        raise exc

    with pytest.raises(type(exc)):
        with rewind.record(trace_path):
            call_llm(prompt="hi")
    return call_llm


def test_replayed_provider_error_is_catchable_as_original_class(trace_path):
    exc = FakeProviderError("service overloaded", status_code=529, response=object())
    call_llm = _record_error(trace_path, exc)
    constructions_before = FakeProviderError.constructions

    with rewind.replay(trace_path):
        # THE FIX: the replayed error is catchable as the ORIGINAL class.
        with pytest.raises(FakeProviderError) as ei:
            call_llm(prompt="hi")

    e = ei.value
    assert isinstance(e, ReplayedError)          # ...and still a ReplayedError
    assert e.status_code == 529                    # provider attr reconstructed
    assert "service overloaded" in str(e)          # message preserved
    assert e.original_type == "FakeProviderError"
    assert e.step == 0
    # __init__ was NOT called on replay (it would have raised without a response)
    assert FakeProviderError.constructions == constructions_before


def test_agent_error_recovery_reproduces_offline(trace_path):
    """The production case: agent catches the provider error and retries."""
    live = {"n": 0}

    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        live["n"] += 1
        if live["n"] == 1:
            raise FakeProviderError("transient", status_code=500, response=object())
        return "recovered answer"

    def agent(task):
        try:
            return call_llm(prompt=task)
        except FakeProviderError:
            return call_llm(prompt=task + " (retry)")

    with rewind.record(trace_path):
        recorded = agent("do the thing")
    assert recorded == "recovered answer"
    assert len(rewind.Trace.load(trace_path)) == 2  # error event + successful retry

    # Replay offline: the recovery path must run again and reach the recorded
    # retry. If the replayed error were not catchable as FakeProviderError, the
    # except clause would miss it and the run would crash instead of recover.
    live["n"] = 0
    with rewind.replay(trace_path):
        replayed = agent("do the thing")
    assert replayed == "recovered answer"
    assert live["n"] == 0  # fully served from the trace, never went live


def test_still_a_replayed_error_for_except_replayederror(trace_path):
    """Existing code that catches rewind.ReplayedError keeps working."""
    exc = FakeProviderError("boom", status_code=503, response=object())
    call_llm = _record_error(trace_path, exc)
    with rewind.replay(trace_path):
        with pytest.raises(ReplayedError):
            call_llm(prompt="hi")


# -- make_replayed_error unit behaviour: graceful fallback ---------------------

def test_make_replayed_error_falls_back_when_class_unresolvable():
    """Old traces (only {type,message}) and renamed/uninstalled classes fall
    back to a plain ReplayedError instead of raising during reconstruction."""
    err = {"type": "SomeVanishedError", "message": "gone"}
    e = make_replayed_error(err, step=3)
    assert type(e) is ReplayedError
    assert e.original_type == "SomeVanishedError"
    assert e.step == 3

    bogus = {"type": "X", "message": "m", "module": "no.such.module",
             "qualname": "Nope"}
    e2 = make_replayed_error(bogus, step=1)
    assert type(e2) is ReplayedError


def test_make_replayed_error_reconstructs_known_class():
    err = {
        "type": "FakeProviderError", "message": "overloaded",
        "module": FakeProviderError.__module__, "qualname": "FakeProviderError",
        "attrs": {"status_code": 429},
    }
    before = FakeProviderError.constructions
    e = make_replayed_error(err, step=0)
    assert isinstance(e, FakeProviderError)
    assert isinstance(e, ReplayedError)
    assert e.status_code == 429
    assert str(e) == "overloaded"
    assert FakeProviderError.constructions == before  # __init__ bypassed


# -- the same contract for errors raised DURING stream iteration ---------------

def test_stream_error_recovery_reproduces_offline(trace_path):
    """The streaming twin of test_agent_error_recovery_reproduces_offline: an
    agent that catches a provider error raised MID-STREAM and retries must
    reproduce that recovery on replay. Regression for the gap where replayed
    mid-stream errors were plain ReplayedError (never catchable as the
    provider class), so the recovery path silently didn't run offline."""
    from rewind.integrations import (
        RecordingStream,
        ReplayStream,
        _stream_error,
        _stream_step,
    )
    from rewind.session import stream_intercept
    from rewind.trace import STREAM_KEY

    live = {"n": 0}

    def open_stream(prompt):
        """What a patched provider's create(stream=True) does, minus the SDK."""
        tag, payload = stream_intercept("llm", "prov.stream", {"prompt": prompt})
        if tag == "replay":
            return ReplayStream(
                payload[STREAM_KEY],
                error=_stream_error(payload),
                step=_stream_step(payload),
            )
        live["n"] += 1
        first = live["n"] == 1

        def gen():
            yield "he"
            if first:
                raise FakeProviderError(
                    "stream died", status_code=502, response=object()
                )
            yield "llo"

        return RecordingStream(gen(), payload, lambda c: c)

    def agent():
        try:
            return "".join(open_stream("say hello"))
        except FakeProviderError:
            return "".join(open_stream("say hello (retry)"))

    with rewind.record(trace_path):
        recorded = agent()
    assert recorded == "hello"
    assert len(rewind.Trace.load(trace_path)) == 2  # errored stream + retry

    live_calls_before = live["n"]
    with rewind.replay(trace_path):
        replayed = agent()
    assert replayed == "hello"
    assert live["n"] == live_calls_before  # fully served from the trace


def test_anthropic_message_stream_mid_error_replays_as_original(trace_path):
    """messages.stream(): a mid-iteration error must be RECORDED (not dropped as
    a plain truncation) and must replay catchable as the original class -- for
    iteration and for get_final_message() alike."""
    from rewind.integrations import _AnthropicStreamManager
    from rewind.trace import STREAM_ERROR_KEY, STREAM_KEY

    raw_events = [
        {"type": "message_start", "message": {"id": "m1"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "par"}},
    ]

    class FakeRealStream:
        def __iter__(self):
            yield from raw_events
            raise FakeProviderError(
                "overloaded mid-stream", status_code=529, response=object()
            )

        def close(self):
            pass

    class FakeManager:
        def __enter__(self):
            return FakeRealStream()

        def __exit__(self, *exc):
            return False

    def mgr():
        return _AnthropicStreamManager(
            FakeManager, {"prompt": "x"}, "anthropic.messages.stream"
        )

    seen = []
    with rewind.record(trace_path):
        with pytest.raises(FakeProviderError, match="overloaded mid-stream"):
            with mgr() as s:
                for ev in s:
                    seen.append(ev)
    assert [e["type"] for e in seen] == ["message_start", "content_block_delta"]

    ev = rewind.Trace.load(trace_path).events[0]
    assert ev.error is None  # error lives in the body: chunks were consumed
    assert [c["type"] for c in ev.response[STREAM_KEY]] == [
        "message_start", "content_block_delta",
    ]
    assert ev.response[STREAM_ERROR_KEY]["qualname"] == "FakeProviderError"

    # Replay 1: iteration re-yields the consumed events, then raises an
    # exception catchable AS the provider class, with the real step. Replayed
    # chunks are dicts on SDK-less installs and real Raw*StreamEvent objects
    # when anthropic can revive them -- compare via the same attr-or-key
    # accessor the library uses.
    from rewind.integrations import _get

    got = []
    with rewind.replay(trace_path):
        with mgr() as rs:
            with pytest.raises(FakeProviderError) as ei:
                for ev in rs:
                    got.append(ev)
    assert [_get(e, "type") for e in got] == ["message_start", "content_block_delta"]
    assert isinstance(ei.value, ReplayedError)
    assert ei.value.step == 0
    assert ei.value.status_code == 529

    # Replay 2: get_final_message() on the errored stream raises the same
    # provider-class error, not a misleading "caller aborted" DivergenceError.
    with rewind.replay(trace_path):
        with mgr() as rs:
            with pytest.raises(FakeProviderError):
                rs.get_final_message()


def test_async_anthropic_message_stream_mid_error_replays_as_original(trace_path):
    """Async twin of the test above, through _AsyncAnthropicStreamManager."""
    import asyncio

    from rewind.integrations import _AsyncAnthropicStreamManager

    raw_events = [
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "he"}},
    ]

    class FakeRealStream:
        def __aiter__(self):
            async def gen():
                for e in raw_events:
                    yield e
                raise FakeProviderError(
                    "async mid-stream", status_code=529, response=object()
                )

            return gen()

        async def close(self):
            pass

    class FakeManager:
        async def __aenter__(self):
            return FakeRealStream()

        async def __aexit__(self, *exc):
            return False

    def mgr():
        return _AsyncAnthropicStreamManager(
            FakeManager, {"prompt": "x"}, "anthropic.messages.stream"
        )

    async def consume():
        texts = []
        async with mgr() as s:
            async for ev in s:
                texts.append(ev)
        return texts

    with rewind.record(trace_path):
        with pytest.raises(FakeProviderError, match="async mid-stream"):
            asyncio.run(consume())

    with rewind.replay(trace_path):
        with pytest.raises(FakeProviderError) as ei:
            asyncio.run(consume())
    assert isinstance(ei.value, ReplayedError)
    assert ei.value.step == 0


# -- the synthetic .response shim: retry-after recovery offline -----------------

class FakeHTTPResponse:
    """Shaped like the slice of httpx.Response provider errors expose."""

    def __init__(self, status_code, headers, body=None):
        self.status_code = status_code
        self.headers = headers
        self._body = body

    def json(self):
        return self._body

    @property
    def text(self):
        import json as _json

        return _json.dumps(self._body) if self._body is not None else ""


class FakeStatusError(Exception):
    """Shaped like openai/anthropic APIStatusError: wraps the live response."""

    def __init__(self, message, *, response, body=None):
        self.response = response
        self.status_code = response.status_code
        self.body = body
        super().__init__(message)


def test_replayed_error_exposes_response_shim(trace_path):
    """Recovery code that reads e.response.headers['retry-after'] and
    e.response.status_code must reproduce offline. The live httpx response
    can't be recorded -- its commonly-read scalars are, and come back on a
    synthetic shim."""

    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        body = {"error": {"type": "rate_limit"}}
        raise FakeStatusError(
            "overloaded",
            response=FakeHTTPResponse(
                429, {"retry-after": "7", "x-request-id": "r1"}, body
            ),
            body=body,
        )

    waited = []

    def agent():
        try:
            return call_llm(prompt="hi")
        except FakeStatusError as e:
            waited.append(e.response.headers["retry-after"])
            assert e.response.status_code == 429
            assert e.response.json() == {"error": {"type": "rate_limit"}}
            assert "rate_limit" in e.response.text
            return "backed off"

    with rewind.record(trace_path):
        assert agent() == "backed off"
    assert waited == ["7"]

    with rewind.replay(trace_path):
        assert agent() == "backed off"
    assert waited == ["7", "7"], "retry-after recovery must reproduce offline"


def test_replayed_response_shim_unknown_attr_is_named_attributeerror(trace_path):
    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        raise FakeStatusError(
            "boom", response=FakeHTTPResponse(500, {"content-type": "application/json"})
        )

    with pytest.raises(FakeStatusError):
        with rewind.record(trace_path):
            call_llm(prompt="hi")

    with rewind.replay(trace_path):
        with pytest.raises(FakeStatusError) as ei:
            call_llm(prompt="hi")
    with pytest.raises(AttributeError, match="rewind|recorded trace"):
        _ = ei.value.response.request  # never recorded: loud, named failure


def test_response_headers_pass_through_redactor(trace_path):
    """Headers can carry secrets (cookies, auth echoes); the redactor must see
    them before they touch disk."""

    def scrub(payload):
        if isinstance(payload, dict):
            return {k: ("<redacted>" if k == "set-cookie" else scrub(v))
                    for k, v in payload.items()}
        if isinstance(payload, list):
            return [scrub(v) for v in payload]
        return payload

    @rewind.tool(name="t")
    def t():
        raise FakeStatusError(
            "boom",
            response=FakeHTTPResponse(401, {"set-cookie": "session=SECRET-COOKIE"}),
        )

    with pytest.raises(FakeStatusError):
        with rewind.record(trace_path, redact=scrub):
            t()
    assert "SECRET-COOKIE" not in trace_path.read_text()
