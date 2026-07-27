"""Regression tests for the Anthropic-specific bugs found in the v0.7.0 review.

Split from test_review_regressions.py because these need the real `anthropic`
SDK (driven offline through httpx.MockTransport); the rest of the review
regressions must still run in an SDK-free environment.
"""

from __future__ import annotations

import asyncio
import json
import warnings

import pytest

import rewind

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx")


@pytest.fixture(autouse=True)
def _anthropic_patched():
    """Every test here drives the real SDK through patch_anthropic()."""
    from rewind.integrations import patch_anthropic

    unpatch = patch_anthropic()
    try:
        yield
    finally:
        unpatch()

_SSE = [
    {"type": "message_start",
     "message": {"id": "m1", "type": "message", "role": "assistant", "model": "m",
                 "content": [], "stop_reason": None, "stop_sequence": None,
                 "usage": {"input_tokens": 1, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "text_delta", "text": "hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
]

_MESSAGE = {
    "id": "m1", "type": "message", "role": "assistant", "model": "m",
    "content": [{"type": "text", "text": '{"city":"Paris"}'}],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _transport(kind, *, poisoned=False):
    def handler(request):
        if poisoned:
            raise AssertionError(f"LIVE NETWORK during replay: {request.url}")
        if kind == "429":
            return httpx.Response(
                429, json={"error": {"message": "rate limited", "type": "rate_limit_error"}}
            )
        if kind == "sse":
            body = "".join(
                f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in _SSE
            ).encode()
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=body
            )
        return httpx.Response(200, json=_MESSAGE)

    return httpx.MockTransport(handler)


def _client(kind, *, poisoned=False, is_async=False):
    cls = anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
    key = "http_client"
    hc = (
        httpx.AsyncClient(transport=_transport(kind, poisoned=poisoned))
        if is_async
        else httpx.Client(transport=_transport(kind, poisoned=poisoned))
    )
    return cls(api_key="k", base_url="https://mock.test", max_retries=0, **{key: hc})


ARGS = dict(model="m", max_tokens=16, messages=[{"role": "user", "content": "hi"}])


def test_stream_open_failure_records_an_error_not_an_empty_success(tmp_path):
    """`messages.stream()` failing at OPEN was recorded as a successful empty
    stream (error=None, __rewind_stream__: []), because the unfinalized
    recorder fell through to Session.close(). On replay the agent therefore did
    NOT get its exception and took the opposite branch from the live run --
    silently, with the exception missing from the trace entirely."""
    path = tmp_path / "s.rewind"
    with rewind.record(str(path)):
        with pytest.raises(anthropic.RateLimitError):
            with _client("429").messages.stream(**ARGS) as s:
                for _ in s.text_stream:
                    pass

    ev = rewind.Trace.load(str(path)).events[0]
    assert ev.error is not None and ev.error["type"] == "RateLimitError"
    assert ev.response is None, "a failed open must not record a stream body"

    with rewind.replay(str(path)):
        with pytest.raises(anthropic.RateLimitError):
            with _client("429", poisoned=True).messages.stream(**ARGS) as s:
                for _ in s.text_stream:
                    pass


def test_async_stream_open_failure_records_an_error(tmp_path):
    """Async twin of the above -- the two managers must not drift."""
    path = tmp_path / "sa.rewind"

    async def go(poisoned):
        async with _client("429", poisoned=poisoned, is_async=True).messages.stream(
            **ARGS
        ) as s:
            async for _ in s.text_stream:
                pass

    with rewind.record(str(path)):
        with pytest.raises(anthropic.RateLimitError):
            asyncio.run(go(False))

    ev = rewind.Trace.load(str(path)).events[0]
    assert ev.error is not None and ev.error["type"] == "RateLimitError"
    assert ev.response is None

    with rewind.replay(str(path)):
        with pytest.raises(anthropic.RateLimitError):
            asyncio.run(go(True))


def test_stream_open_failure_reproduces_the_agents_fallback_branch(tmp_path):
    """The user-visible shape of the bug: an agent that falls back to a cheaper
    model on overload took the FALLBACK branch live and the PRIMARY branch on
    replay, returning empty text."""
    path = tmp_path / "fb.rewind"

    def run(clients):
        try:
            with clients[0].messages.stream(**ARGS) as s:
                return "primary", "".join(s.text_stream)
        except anthropic.RateLimitError:
            return "fallback", clients[1].messages.create(**ARGS).content[0].text

    with rewind.record(str(path)):
        live = run([_client("429"), _client("json")])
    with rewind.replay(str(path)):
        replayed = run([_client("429", poisoned=True), _client("json", poisoned=True)])

    assert live[0] == "fallback"
    assert replayed == live


@pytest.mark.parametrize("namespace", ["messages", "beta.messages"])
def test_stream_helper_is_patched_in_both_namespaces(tmp_path, namespace):
    """`beta.messages.stream` builds its request through _post directly, so the
    class-level `create` patch never reached it: ZERO events recorded, no
    PatchGapWarning, and a live socket on every "offline" replay."""
    path = tmp_path / f"{namespace.replace('.', '_')}.rewind"

    def resolve(client):
        obj = client
        for part in namespace.split("."):
            obj = getattr(obj, part)
        return obj

    with rewind.record(str(path)):
        with resolve(_client("sse")).stream(**ARGS) as s:
            live = "".join(s.text_stream)

    assert live == "hello"
    assert len(rewind.Trace.load(str(path)).events) == 1

    with rewind.replay(str(path)):
        with resolve(_client("sse", poisoned=True)).stream(**ARGS) as s:
            assert "".join(s.text_stream) == "hello"


@pytest.mark.parametrize("namespace", ["messages", "beta.messages"])
def test_parse_is_patched_in_both_namespaces(tmp_path, namespace):
    """`messages.parse` / `beta.messages.parse` were unpatched for the same
    reason as beta stream: nothing recorded, live network on replay."""
    pydantic = pytest.importorskip("pydantic")

    class Out(pydantic.BaseModel):
        city: str

    path = tmp_path / f"parse_{namespace.replace('.', '_')}.rewind"

    def resolve(client):
        obj = client
        for part in namespace.split("."):
            obj = getattr(obj, part)
        return obj

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.record(str(path)):
            resolve(_client("json")).parse(output_format=Out, **ARGS)

        assert len(rewind.Trace.load(str(path)).events) == 1

        with rewind.replay(str(path)):
            resolve(_client("json", poisoned=True)).parse(output_format=Out, **ARGS)


def test_successful_stream_still_records_its_chunks(tmp_path):
    """Guard against over-correcting: the at-open error path must not disturb
    ordinary successful streaming."""
    path = tmp_path / "ok.rewind"
    with rewind.record(str(path)):
        with _client("sse").messages.stream(**ARGS) as s:
            assert "".join(s.text_stream) == "hello"

    ev = rewind.Trace.load(str(path)).events[0]
    assert ev.error is None
    assert len(ev.response["__rewind_stream__"]) == len(_SSE)
