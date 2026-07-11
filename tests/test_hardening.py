"""Pre-publish hardening: confirmed correctness/robustness bugs.

Each test reproduces a bug found in the pre-publish audit and pins the
fixed behavior.
"""

from __future__ import annotations

import asyncio
import os
import re
import warnings

import pytest

import rewind
from rewind.trace import Trace, to_jsonable


# -- trace robustness -------------------------------------------------------


def test_record_meta_with_non_json_value_does_not_crash(tmp_path):
    """meta is 'an arbitrary dict'; a non-JSON value must not crash the run."""
    path = tmp_path / "m.rewind"
    with rewind.record(path, meta={"obj": object(), "n": 1}):
        pass
    loaded = Trace.load(path)
    assert loaded.meta["n"] == 1  # header survived


def test_load_rejects_non_dict_event_line(tmp_path):
    """A valid-JSON but non-object event line is corruption, not a crash."""
    path = tmp_path / "bad.rewind"
    path.write_text(
        '{"rewind_format":1,"created_at":0,"meta":{}}\n[1,2,3]\n'
    )
    with pytest.raises(rewind.TraceFormatError):
        Trace.load(path)


def test_load_rejects_non_integer_version(tmp_path):
    """A string version must be a clean TraceFormatError, not a TypeError."""
    path = tmp_path / "v.rewind"
    path.write_text('{"rewind_format":"1","created_at":0,"meta":{}}\n')
    with pytest.raises(rewind.TraceFormatError):
        Trace.load(path)


def test_to_jsonable_handles_self_referential_structure():
    """A cycle degrades gracefully instead of raising RecursionError."""
    d: dict = {"a": 1}
    d["self"] = d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = to_jsonable(d)  # must not raise
    assert result["a"] == 1


def test_repr_fallback_is_stable_across_instances(tmp_path):
    """Memory addresses in the repr fallback must not enter the fingerprint,
    or an unchanged program diverges on replay from a fresh process."""

    class Widget:  # default repr contains '<... at 0x...>'
        pass

    @rewind.tool(name="use")
    def use(w):
        return "ok"

    # Hold both alive so they have genuinely distinct addresses (a freed
    # instance's address is often reused, which would hide the bug).
    w_rec, w_replay = Widget(), Widget()
    assert id(w_rec) != id(w_replay)

    path = tmp_path / "w.rewind"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.record(path):
            use(w_rec)
        # Replay with a DIFFERENT instance (new address) must still match.
        with rewind.replay(path):
            use(w_replay)  # no DivergenceError


# -- session correctness ----------------------------------------------------


def test_require_full_consumption_does_not_mask_body_exception(tmp_path):
    """When the body raises, the caller must see that error, not the
    consumption AssertionError from the finally block."""

    @rewind.llm(name="ask")
    def ask(p):
        return "a"

    path = tmp_path / "c.rewind"
    with rewind.record(path):
        ask("x")
        ask("y")

    with pytest.raises(rewind.DivergenceError):
        with rewind.replay(path, require_full_consumption=True):
            ask("DIFFERENT")  # diverges at step 0


def test_redaction_of_request_does_not_break_strict_replay(tmp_path):
    """A redactor that scrubs the request must still replay strictly:
    matching identity is the real call, not the redacted view."""

    def scrub(payload):
        if isinstance(payload, dict) and "kwargs" in payload:
            payload["kwargs"] = {
                k: v for k, v in payload["kwargs"].items() if k != "api_key"
            }
        return payload

    @rewind.llm(name="q")
    def q(**kw):
        return "ok"

    path = tmp_path / "r.rewind"
    with rewind.record(path, redact=scrub):
        q(prompt="hi", api_key="sk-xyz")

    # the secret must not be on disk...
    assert "sk-xyz" not in path.read_text()
    # ...but the identical call must still replay.
    with rewind.replay(path):
        result = q(prompt="hi", api_key="sk-xyz")
    assert result == "ok"


def test_redaction_scrubs_exception_messages(tmp_path):
    """Secrets in an exception message must be redactable too."""

    def scrub(payload):
        # Recursively replace any string mentioning a secret token.
        if isinstance(payload, dict):
            return {k: scrub(v) for k, v in payload.items()}
        if isinstance(payload, list):
            return [scrub(v) for v in payload]
        if isinstance(payload, str) and "sk-" in payload:
            return "<redacted>"
        return payload

    @rewind.tool(name="boom")
    def boom(**kw):
        raise ValueError("token sk-12345 leaked")

    path = tmp_path / "e.rewind"
    with pytest.raises(ValueError):
        with rewind.record(path, redact=scrub):
            boom(api_key="sk-12345")

    assert "sk-12345" not in path.read_text()


def test_cancelled_async_call_does_not_corrupt_seq_ordering(tmp_path):
    """A cancelled recorded call must not leave a seq hole that reorders
    the trace."""

    async def run():
        @rewind.llm(name="slow")
        async def slow(**kw):
            await asyncio.sleep(10)
            return "done"

        @rewind.llm(name="fast")
        async def fast(**kw):
            return "quick"

        path = tmp_path / "cancel.rewind"
        with rewind.record(path):
            await fast(x=1)
            task = asyncio.create_task(slow(x=2))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await fast(x=3)
        return Trace.load(path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = asyncio.run(run())
    seqs = [e.seq for e in trace.events]
    assert seqs == list(range(len(seqs))), f"seq hole: {seqs}"


def test_break_at_out_of_range_is_rejected(tmp_path):
    """An impossible breakpoint should fail loudly, not silently no-op."""

    @rewind.llm(name="ask")
    def ask(p):
        return "a"

    path = tmp_path / "b.rewind"
    with rewind.record(path):
        ask("a")

    with pytest.raises(ValueError, match="break_at"):
        with rewind.replay(path, break_at=99):
            ask("a")


# -- follow-ups from adversarial verification -------------------------------


def test_repr_fallback_preserves_meaningful_hex_in_custom_repr():
    """Address-stripping must only touch CPython's default '<... at 0x..>'
    form, not hex that a custom __repr__ uses as real data -- else two
    distinct objects collapse to one fingerprint and replay serves the
    wrong response."""

    class Color:
        def __init__(self, rgb):
            self.rgb = rgb

        def __repr__(self):
            return f"<Color 0x{self.rgb:06X}>"

    red = to_jsonable(Color(0xFF0000), warn=False)
    green = to_jsonable(Color(0x00FF00), warn=False)
    assert red != green, f"distinct colors collapsed: {red} == {green}"


def test_default_repr_addresses_still_stripped():
    """The default '<Foo object at 0x..>' repr must still lose its address."""

    class Foo:
        pass

    a, b = Foo(), Foo()
    assert id(a) != id(b)
    ja = to_jsonable(a, warn=False)
    jb = to_jsonable(b, warn=False)
    assert ja == jb, f"default-repr instances should match: {ja} != {jb}"
    assert "0x" not in ja["__repr__"] or "…" in ja["__repr__"]


def test_load_rejects_scalar_header_line(tmp_path):
    """A header line that is valid JSON but not an object must be a clean
    TraceFormatError, not a raw TypeError from the membership test."""
    for bad in ("42", "null", "true", "1.5"):
        path = tmp_path / f"h_{bad}.rewind"
        path.write_text(f"{bad}\n")
        with pytest.raises(rewind.TraceFormatError):
            Trace.load(path)


def test_record_meta_with_non_string_key_does_not_crash(tmp_path):
    """default=repr rescues non-JSON values but not non-string keys; meta
    must be sanitized so a tuple/int key can't crash record()."""
    path = tmp_path / "k.rewind"
    with rewind.record(path, meta={("a", "b"): 1, "ok": 2}):
        pass
    loaded = Trace.load(path)
    assert loaded.meta["ok"] == 2


# -- round 2: CLI robustness + serialization depth --------------------------


def test_cli_tolerates_reshaped_error_dict(tmp_path, capsys):
    """A redactor may reshape the error dict (drop 'type'/'message'); the CLI
    must not KeyError when displaying such a trace."""

    def reshape(payload):
        if isinstance(payload, dict) and set(payload) == {"type", "message"}:
            return {"scrubbed": True}
        return payload

    @rewind.tool(name="boom")
    def boom(**kw):
        raise ValueError("secret token")

    path = tmp_path / "err.rewind"
    with pytest.raises(ValueError):
        with rewind.record(path, redact=reshape):
            boom()

    from rewind import cli

    assert cli.main(["stats", str(path)]) == 0
    assert cli.main(["show", str(path), "-v"]) == 0


def test_cli_tolerates_non_finite_timestamp(tmp_path, capsys):
    """A trace with a non-finite/out-of-range timestamp must not crash the CLI."""
    import json

    path = tmp_path / "ts.rewind"
    path.write_text(
        json.dumps({"rewind_format": 1, "created_at": float("inf"), "meta": {}}) + "\n"
        + json.dumps({
            "seq": 0, "kind": "llm", "name": "x", "fingerprint": "a",
            "request": {}, "response": {}, "error": None,
            "duration_ms": 0.0, "ts": float("inf"), "live": False,
        }) + "\n"
    )
    from rewind import cli

    assert cli.main(["stats", str(path)]) == 0
    assert cli.main(["show", str(path)]) == 0


def test_to_jsonable_depth_limited_on_deep_finite_structure():
    """A very deep (finite, non-cyclic) structure degrades gracefully instead
    of crashing recording with RecursionError."""
    d = cur = {}
    for _ in range(5000):
        cur["x"] = {}
        cur = cur["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = to_jsonable(d)  # must not raise RecursionError
    assert isinstance(result, dict)


# -- round 2: bytes round-trip on replay ------------------------------------


def test_bytes_round_trip_through_replay(tmp_path):
    """The README promises bytes round-trip losslessly; a @rewind.tool that
    returns bytes must get bytes back on replay, not a marker dict."""
    @rewind.tool(name="read_blob")
    def read_blob(path):
        return b"\x89PNG\x01\x02 binary payload"

    @rewind.tool(name="read_text_bytes")
    def read_text_bytes(path):
        return "café".encode("utf-8")

    path = tmp_path / "b.rewind"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.record(path):
            live_a = read_blob("x")
            live_b = read_text_bytes("y")
        with rewind.replay(path):
            replay_a = read_blob("x")
            replay_b = read_text_bytes("y")

    assert replay_a == live_a == b"\x89PNG\x01\x02 binary payload"
    assert replay_b == live_b == "café".encode("utf-8")
    assert isinstance(replay_a, bytes) and isinstance(replay_b, bytes)


def test_repr_and_cycle_markers_are_not_revived(tmp_path):
    """Only the lossless byte markers are revived; lossy markers stay as-is."""
    from rewind.trace import from_jsonable

    assert from_jsonable({"__repr__": "<X at 0x…>"}) == {"__repr__": "<X at 0x…>"}
    assert from_jsonable({"__cycle__": "<circular>"}) == {"__cycle__": "<circular>"}
    # a real dict that merely resembles a marker but isn't exactly one is left alone
    assert from_jsonable({"__bytes_utf8__": "hi", "extra": 1}) == {
        "__bytes_utf8__": "hi", "extra": 1
    }


def test_replay_tolerates_reshaped_error_dict(tmp_path):
    """Replaying a trace whose error dict a redactor reshaped must raise a
    clean ReplayedError, not KeyError deep in the serve path."""
    def reshape(payload):
        if isinstance(payload, dict) and set(payload) == {"type", "message"}:
            return {"note": "scrubbed"}
        return payload

    @rewind.tool(name="boom")
    def boom(**kw):
        raise ValueError("secret")

    path = tmp_path / "e.rewind"
    with pytest.raises(ValueError):
        with rewind.record(path, redact=reshape):
            boom()

    with pytest.raises(rewind.ReplayedError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rewind.replay(path):
                boom()


def test_load_rejects_non_dict_meta(tmp_path):
    """A header whose 'meta' is not an object must be a clean TraceFormatError,
    not a later TypeError in fork(save_as=...)'s dict(trace.meta)."""
    import json

    path = tmp_path / "m.rewind"
    path.write_text(json.dumps({"rewind_format": 1, "created_at": 0, "meta": [1, 2]}) + "\n")
    with pytest.raises(rewind.TraceFormatError):
        Trace.load(path)


# -- round 2 additions: close documented gaps -------------------------------


def test_fork_applies_redactor_to_live_suffix(tmp_path):
    """fork(save_as=..., redact=...) must scrub live-suffix events before they
    hit disk -- a fork of a redacted trace must not leak new secrets."""
    @rewind.llm(name="q")
    def q(**kw):
        return {"answer": "ok"}

    base = tmp_path / "base.rewind"
    with rewind.record(base):
        q(prompt="hello")

    def scrub(payload):
        if isinstance(payload, dict) and "kwargs" in payload:
            payload["kwargs"] = {
                k: ("<redacted>" if k == "api_key" else v)
                for k, v in payload["kwargs"].items()
            }
        return payload

    forked = tmp_path / "forked.rewind"
    # fork at 0: everything is live suffix; the live call carries a secret.
    with rewind.fork(base, at=0, save_as=forked, redact=scrub) as s:
        q(prompt="hello", api_key="sk-SECRET")

    assert "sk-SECRET" not in forked.read_text()
    assert len(s.new_events) == 1


# -- concurrency: sync record must not hold the lock across the live call ----


def test_sync_record_does_not_serialize_concurrent_live_calls(trace_path):
    """A slow synchronous recorded call must not hold the session lock across
    its live call: two recorded sync calls in separate threads have to be able
    to run their live bodies concurrently. If the lock is held across the live
    call, thread B can't even enter the session while A is mid-call, so A's
    body (which waits on B) deadlocks -- the exact event-loop-stall footgun."""
    import contextvars
    import threading

    a_in_live = threading.Event()
    b_unblocked_a = threading.Event()
    results: dict[str, str] = {}

    @rewind.tool(name="slow_a")
    def slow_a() -> str:
        a_in_live.set()  # we are now inside A's LIVE body
        # If the lock is held across the live call, B never runs and this waits
        # out the timeout -> the assert fails deterministically (no 10s hang).
        assert b_unblocked_a.wait(timeout=3.0), "B never ran: lock held across live call"
        return "a"

    @rewind.tool(name="quick_b")
    def quick_b() -> str:
        assert a_in_live.wait(timeout=3.0), "A never reached its live body"
        b_unblocked_a.set()  # unblock A from inside B's live body
        return "b"

    with rewind.record(trace_path):
        # Raw threads start with an empty context; copy the session in. Two
        # distinct copies (same Session) so each thread can run its own.
        ctx_a = contextvars.copy_context()
        ctx_b = contextvars.copy_context()
        ta = threading.Thread(
            target=lambda: results.__setitem__("a", ctx_a.run(slow_a)), daemon=True
        )
        tb = threading.Thread(
            target=lambda: results.__setitem__("b", ctx_b.run(quick_b)), daemon=True
        )
        ta.start()
        tb.start()
        ta.join(timeout=8.0)
        tb.join(timeout=8.0)

    assert results == {"a": "a", "b": "b"}, "concurrent recorded live calls deadlocked"
    # Both calls were recorded, seq-ordered.
    tr = Trace.load(trace_path)
    assert {e.name for e in tr.events} == {"slow_a", "quick_b"}
    assert [e.seq for e in tr.events] == [0, 1]


def test_trace_load_warns_on_seq_hole(tmp_path):
    """A concurrent record that crashed mid-flight can leave a seq HOLE (later
    seqs flushed, a middle one missing). Trace.load's seq-sort would otherwise
    silently produce events[i].seq != i and desync positional replay -- warn."""
    from rewind.trace import Event, Trace

    tr = Trace(events=[
        Event(seq=0, kind="llm", name="a", fingerprint="f0", request={}, response={}),
        Event(seq=1, kind="llm", name="b", fingerprint="f1", request={}, response={}),
        Event(seq=3, kind="llm", name="d", fingerprint="f3", request={}, response={}),  # 2 missing
    ])
    p = tmp_path / "holed.rewind"
    tr.dump(p)
    with pytest.warns(UserWarning, match="seq"):
        loaded = Trace.load(p)
    assert [e.seq for e in loaded.events] == [0, 1, 3]  # still loads what's there


def test_trace_load_contiguous_seqs_no_warning(tmp_path):
    from rewind.trace import Event, Trace

    tr = Trace(events=[
        Event(seq=i, kind="llm", name=str(i), fingerprint=f"f{i}", request={}, response={})
        for i in range(3)
    ])
    p = tmp_path / "ok.rewind"
    tr.dump(p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        Trace.load(p)


def test_to_jsonable_pydantic_anyurl_serializes_json_native_not_repr():
    """A recorded pydantic model whose field is an AnyUrl (e.g. an mcp
    ReadResourceResult's contents[].uri) must serialize to a plain string via
    pydantic's JSON mode, not a lossy {'__repr__': "AnyUrl(...)"} blob that
    fails to revive on replay (regression: patch_mcp read_resource round-trip).
    """
    pydantic = pytest.importorskip("pydantic")

    class Content(pydantic.BaseModel):
        uri: pydantic.AnyUrl
        text: str

    class Result(pydantic.BaseModel):
        contents: list[Content]

    obj = Result(contents=[Content(uri="file://greeting/", text="hi")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = to_jsonable(obj)
    lossy = [w for w in caught if issubclass(w.category, rewind.LossySerializationWarning)]
    assert not lossy, f"AnyUrl must serialize cleanly: {[str(w.message) for w in lossy]}"
    assert isinstance(out["contents"][0]["uri"], str), out["contents"][0]["uri"]
    assert "__repr__" not in str(out)
    # And the JSON-native form must revive back into the real pydantic model.
    assert Result.model_validate(out).contents[0].uri == obj.contents[0].uri


def test_to_jsonable_non_finite_floats_stay_valid_json():
    """NaN/Infinity have no portable JSON literal; the trace must degrade them
    (repr marker + warning), never write a bare `NaN`/`Infinity` token that
    breaks strict JSON parsers (node/jq) and the git-diffable format promise."""
    import json
    for bad in (float("nan"), float("inf"), float("-inf")):
        out = to_jsonable({"v": bad}, warn=False)
        # allow_nan=False raises if any non-finite float leaked through:
        json.dumps(out, allow_nan=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        to_jsonable(float("nan"))
    assert any(issubclass(w.category, rewind.LossySerializationWarning) for w in caught)


def test_to_jsonable_stringified_key_collision_is_not_silent():
    """{1: 'a', '1': 'b'} both stringify to '1'; one entry is lost. That data
    loss must at least surface as a LossySerializationWarning, not vanish."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = to_jsonable({1: "a", "1": "b"})
    assert any(issubclass(w.category, rewind.LossySerializationWarning) for w in caught), \
        f"silent key collision, got {out}"


# -- provider re-entrancy: one logical SDK call must record once ------------


def test_provider_reentrancy_records_only_outer_call(tmp_path):
    """litellm.completion(model='gpt-4o') internally calls the patched OpenAI
    SDK; with both patched, ONE logical call must record ONCE (not twice), or
    account() doubles cost and replay orphans the nested event."""
    from rewind.session import intercept
    path = tmp_path / "re.rewind"
    order = []
    with rewind.record(path):
        def inner():
            order.append("inner-live")
            return {"inner": True}
        def outer():
            order.append("outer-live")
            return intercept("llm", "openai.chat.completions.create",
                             {"m": "gpt-4o"}, inner, provider=True)
        intercept("llm", "litellm.completion", {"m": "gpt-4o"}, outer, provider=True)
    evs = rewind.Trace.load(path).events
    assert [e.name for e in evs] == ["litellm.completion"], [e.name for e in evs]
    assert order == ["outer-live", "inner-live"], order  # inner body still ran live


def test_provider_reentrancy_async_records_only_outer(tmp_path):
    from rewind.session import intercept_async
    path = tmp_path / "rea.rewind"

    async def run():
        with rewind.record(path):
            async def inner():
                return {"inner": True}
            async def outer():
                return await intercept_async(
                    "llm", "openai.chat.completions.create", {"m": "x"}, inner, provider=True)
            await intercept_async("llm", "litellm.acompletion", {"m": "x"}, outer, provider=True)

    asyncio.run(run())
    evs = rewind.Trace.load(path).events
    assert [e.name for e in evs] == ["litellm.acompletion"], [e.name for e in evs]


def test_decorator_nesting_still_records_both(tmp_path):
    """A @rewind.tool that calls a @rewind.llm are two DISTINCT logical ops;
    the provider re-entrancy guard must NOT suppress legitimate decorator
    nesting."""
    path = tmp_path / "dn.rewind"

    @rewind.llm
    def inner_llm(**r):
        return {"ok": 1}

    @rewind.tool
    def outer_tool():
        return inner_llm(m="x")

    with rewind.record(path):
        outer_tool()
    evs = rewind.Trace.load(path).events
    assert sorted(e.kind for e in evs) == ["llm", "tool"], [(e.kind, e.name) for e in evs]


# -- mid-stream error must preserve the consumed chunks ---------------------


def test_stream_mid_error_records_chunks_and_replays_them(tmp_path):
    """A stream that yields 2 chunks then raises must record those 2 chunks AND
    the error, and replay must re-yield them then raise -- not drop the chunks
    and raise immediately (which diverged from what the agent actually saw)."""
    from rewind.integrations import (
        RecordingStream,
        ReplayStream,
        _stream_error,
        _stream_step,
    )
    from rewind.session import stream_intercept
    from rewind.trace import STREAM_ERROR_KEY, STREAM_KEY

    path = tmp_path / "mid.rewind"

    def live_gen():
        yield "c1"
        yield "c2"
        raise RuntimeError("boom-mid-stream")

    seen = []
    with rewind.record(path):
        tag, rec = stream_intercept("llm", "prov.stream", {"m": "x"})
        assert tag == "record"
        stream = RecordingStream(live_gen(), rec, lambda c: c)
        with pytest.raises(RuntimeError, match="boom-mid-stream"):
            for c in stream:
                seen.append(c)
    assert seen == ["c1", "c2"]

    ev = rewind.Trace.load(path).events[0]
    assert ev.error is None, "mid-stream error must live in the body, not Event.error"
    assert ev.response[STREAM_KEY] == ["c1", "c2"], ev.response
    assert ev.response[STREAM_ERROR_KEY]["type"] == "RuntimeError"

    rseen = []
    with rewind.replay(path):
        tag, payload = stream_intercept("llm", "prov.stream", {"m": "x"})
        assert tag == "replay"
        rs = ReplayStream(
            payload[STREAM_KEY],
            error=_stream_error(payload),
            step=_stream_step(payload),
        )
        # The replayed error must be catchable AS the original class (so agent
        # recovery around stream iteration reproduces), still a ReplayedError,
        # and carry the real step -- not -1.
        with pytest.raises(RuntimeError, match="boom-mid-stream") as ei:
            for c in rs:
                rseen.append(c)
    assert rseen == ["c1", "c2"]
    assert isinstance(ei.value, rewind.ReplayedError)
    assert ei.value.step == 0


def test_stream_create_time_error_still_raises_at_open(tmp_path):
    """A stream whose create() call ITSELF raises (no stream ever opened) keeps
    Event.error, so replay raises at stream-open -- matching the live create-time
    failure. This is the `at_open=True` path the provider integrations take when
    `original(..., stream=True)` raises before returning a stream. (Contrast: a
    stream that OPENED then failed on its first chunk is iterate-time -- see
    test_stream_first_chunk_error_is_iterate_time_not_create_time.)"""
    from rewind.session import stream_intercept
    path = tmp_path / "open.rewind"

    with rewind.record(path):
        tag, rec = stream_intercept("llm", "prov.stream", {"m": "x"})
        # create() raised before a stream existed -> finalize at_open=True
        rec.finalize(error=RuntimeError("boom-at-open"), at_open=True)
    ev = rewind.Trace.load(path).events[0]
    assert ev.error is not None and ev.error["type"] == "RuntimeError"
    assert ev.response is None, "a create-time failure must not leave a stream body"


def test_call_in_unpropagated_thread_warns_not_silent(tmp_path):
    """A decorated call made from a raw thread (empty contextvars context) is
    neither recorded nor served — documented, but it must not be SILENT: with a
    session active in the process, it emits a one-time warning so the user isn't
    left with a mysteriously incomplete trace."""
    import concurrent.futures

    path = tmp_path / "thr.rewind"

    @rewind.tool
    def double(x):
        return x * 2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with rewind.record(path):
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                got = list(ex.map(double, range(3)))
    assert got == [0, 2, 4]  # bodies ran live
    assert len(rewind.Trace.load(path).events) == 0  # but nothing recorded
    assert any("context" in str(w.message).lower() for w in caught), \
        f"unpropagated-thread no-op must warn, got {[str(w.message) for w in caught]}"


def test_no_threadless_warning_without_active_session():
    """No session active -> a decorated call is a plain pass-through and must
    NOT warn (would be noise for ordinary un-recorded use)."""
    @rewind.tool
    def t(x):
        return x + 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert t(1) == 2
    assert not caught, [str(w.message) for w in caught]


# -- Trace.load must degrade corrupt inputs to TraceFormatError -------------


def _hdr():
    import json
    from rewind.trace import FORMAT_VERSION
    return json.dumps({"rewind_format": FORMAT_VERSION, "created_at": 0.0, "meta": {}})


def _ev(seq):
    import json
    return json.dumps({"seq": seq, "kind": "llm", "name": "a", "fingerprint": "f",
                       "request": {}, "response": {}})


def test_trace_load_non_integer_seq_raises_traceformat(tmp_path):
    """A line that is valid JSON + valid Event but whose `seq` is a string/null
    must raise TraceFormatError, not a raw TypeError from the seq sort."""
    from rewind.trace import Trace, TraceFormatError
    for bad in ('"1"', "null"):
        p = tmp_path / f"badseq_{bad.strip(chr(34))}.rewind"
        p.write_text("\n".join([_hdr(), _ev(0), _ev_raw(bad)]) + "\n")
        with pytest.raises(TraceFormatError):
            Trace.load(p)


def _ev_raw(seq_literal):
    return ('{"seq": %s, "kind": "llm", "name": "b", "fingerprint": "g", '
            '"request": {}, "response": {}}' % seq_literal)


def test_trace_load_binary_file_raises_traceformat(tmp_path):
    """A binary / non-UTF-8 file must raise TraceFormatError, not a raw
    UnicodeDecodeError."""
    from rewind.trace import Trace, TraceFormatError
    p = tmp_path / "bin.rewind"
    p.write_bytes(b"\x00\x01\x02\xff\xfe\xfd not utf-8 at all \x80\x81")
    with pytest.raises(TraceFormatError):
        Trace.load(p)


def test_trace_load_non_string_structural_field_raises_traceformat(tmp_path):
    """kind/name/fingerprint drive matching; a non-string one is corrupt and
    must raise TraceFormatError at load, not crash render/CLI downstream."""
    import json
    from rewind.trace import FORMAT_VERSION, Trace, TraceFormatError
    hdr = json.dumps({"rewind_format": FORMAT_VERSION, "created_at": 0.0, "meta": {}})
    for field in ("kind", "name", "fingerprint"):
        ev = {"seq": 0, "kind": "llm", "name": "m", "fingerprint": "f",
              "request": {}, "response": {}}
        ev[field] = None
        p = tmp_path / f"bad_{field}.rewind"
        p.write_text(hdr + "\n" + json.dumps(ev) + "\n")
        with pytest.raises(TraceFormatError):
            Trace.load(p)


# -- Round D: mock helper, auto_patch rollback -----------------------------


def test_scripted_llm_callable_item_receives_request_as_kwargs():
    """Docstring: a callable item is 'called with the request kwargs'. So a
    natural **kwargs callback must work, not raise TypeError."""
    from rewind import ScriptedLLM
    seen = {}

    def cb(**request):
        seen.update(request)
        return "ok"

    llm = ScriptedLLM([cb])
    assert llm.complete(prompt="hi", model="x") == "ok"
    assert seen == {"prompt": "hi", "model": "x"}


def test_scripted_llm_exception_class_is_raised_not_constructed():
    """A scripted Exception CLASS must be raised (like an instance), not
    silently constructed and returned as a 'response'."""
    from rewind import ScriptedLLM
    llm = ScriptedLLM([TimeoutError])
    with pytest.raises(TimeoutError):
        llm.complete(prompt="hi")


def test_auto_patch_rolls_back_on_unexpected_patcher_failure(monkeypatch):
    """A patcher that fails mid-run (non-ImportError, e.g. SDK layout drift)
    must not leak the patches installed before it."""
    from rewind import integrations as I
    installed = []

    def good():
        installed.append("good")
        return lambda: installed.remove("good")

    def bad():
        raise RuntimeError("layout drift")

    monkeypatch.setattr(I, "_PATCHERS", {"good": good, "bad": bad})
    with pytest.raises(RuntimeError):
        I.auto_patch("good", "bad")
    assert installed == [], "auto_patch leaked the 'good' patch (no rollback)"


def test_to_jsonable_set_canonicalized_to_sorted_list_for_stable_fingerprint():
    """A set/frozenset in a request must serialize to a deterministic SORTED
    list, not a hash-order-dependent repr — otherwise fingerprints differ across
    processes (per-process string-hash randomization) and a valid record-now/
    replay-later run spuriously diverges."""
    from rewind.trace import to_jsonable
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = to_jsonable({"s": {"banana", "apple", "cherry"}})
    assert out == {"s": ["apple", "banana", "cherry"]}, out
    assert "__repr__" not in str(out), out
    assert to_jsonable(frozenset([3, 1, 2])) == [1, 2, 3]
    # consistent with tuple->list: a plain type canonicalization, no lossy warning
    lossy = [w for w in caught if issubclass(w.category, rewind.LossySerializationWarning)]
    assert not lossy, [str(w.message) for w in lossy]
    # mixed element types still deterministic (sorted by canonical JSON)
    assert "__repr__" not in str(to_jsonable({1, "a", 2}))


def test_to_jsonable_dict_keys_are_canonicalized_for_stable_fingerprint():
    """A dict KEY that is a frozenset (hash-ordered repr) or a custom object
    (address-bearing repr) must stringify DETERMINISTICALLY. `str(k)` embeds
    hash-order / memory addresses, so the same request fingerprints differently
    in each process — spurious cross-process replay divergence, the sibling of
    the set-VALUE bug. Keys route through the same canonicalization as values."""
    from rewind.trace import to_jsonable
    # frozenset key -> canonical sorted-list JSON string, not hash-ordered repr
    out = to_jsonable({"m": {frozenset(["bravo", "alpha"]): 1}})
    key = next(iter(out["m"]))
    assert key == '["alpha","bravo"]', key
    assert "frozenset" not in key

    # custom-object key -> address normalized (as the value path already does)
    class Node:
        def __repr__(self) -> str:
            return f"<Node at 0x{id(self):x}>"
    out2 = to_jsonable({Node(): 1})
    k2 = next(iter(out2))
    # ellipsis marker present (json.dumps ASCII-escapes U+2026 -> …)
    assert "0x\\u2026" in k2 or "0x…" in k2, k2
    assert not re.search(r"0x[0-9a-fA-F]{3,}", k2), k2  # no raw address leaked


def test_fingerprint_stable_across_processes_with_sets_and_exotic_keys(tmp_path):
    """The definitive cross-process determinism guard: the SAME set/frozenset-
    bearing request must fingerprint IDENTICALLY in fresh interpreters with
    different PYTHONHASHSEED. Before canonicalization, string/bytes hash
    randomization reordered set reprs and leaked into the fingerprint, so a
    valid record-now/replay-later run spuriously diverged. Runs real
    subprocesses because hash randomization is a per-process, start-up choice."""
    import subprocess
    import sys
    from pathlib import Path

    script = tmp_path / "fp_probe.py"
    src = str(Path(__file__).resolve().parent.parent / "src")
    script.write_text(
        "import sys; sys.path.insert(0, %r)\n" % src
        + "from rewind.trace import to_jsonable, fingerprint\n"
        + "class Ref:\n"
        + "    def __repr__(self): return f'<Ref at 0x{id(self):x}>'\n"
        + "req = {'args': [{'a','b','c','z','q','m'}, frozenset([9,3,7,1,5])],\n"
        + "       'kwargs': {'by_fkey': {frozenset(['p','q','r']): 1},\n"
        + "                  'by_obj': {Ref(): 'v'}, 'st': {('b',2),('a',1)},\n"
        + "                  'nested': {'d': {'x','y','z','w'}}}}\n"
        + "print(fingerprint('tool', 'k', to_jsonable(req, warn=False)))\n"
    )
    seeds = ["0", "1", "7", "42", "1234"]
    outs = set()
    for seed in seeds:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, env=env
        )
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert len(outs) == 1, f"fingerprint varied across hash seeds: {outs}"


def test_to_jsonable_pydantic_set_field_sorted_scalars_preserved():
    """A set/frozenset field inside a pydantic model must serialize to a SORTED
    (deterministic) list, while non-JSON scalar fields keep their clean json
    form. pydantic's model_dump(mode="json") flattens a set to a HASH-ORDERED
    list before to_jsonable's set branch can run, so the fingerprint was
    process-unstable for pydantic models with set fields; non-set scalars must
    NOT regress to lossy repr markers in the course of fixing it."""
    import datetime

    pydantic = pytest.importorskip("pydantic")

    class Inner(pydantic.BaseModel):
        s: frozenset[str]

    class M(pydantic.BaseModel):
        tags: set[str]
        url: pydantic.AnyUrl
        when: datetime.datetime
        inner: Inner
        items: list[set[str]]

    m = M(
        tags={"banana", "apple", "cherry", "date", "elderberry"},
        url=pydantic.AnyUrl("https://example.com/p"),
        when=datetime.datetime(2020, 1, 2, 3, 4, 5),
        inner=Inner(s=frozenset({"zeta", "alpha", "mu"})),
        items=[{"c", "b", "a"}],
    )
    out = to_jsonable(m, warn=False)
    assert out["tags"] == ["apple", "banana", "cherry", "date", "elderberry"], out["tags"]
    assert out["inner"]["s"] == ["alpha", "mu", "zeta"], out["inner"]["s"]
    assert out["items"] == [["a", "b", "c"]], out["items"]
    # scalars must stay clean (json mode), NOT degrade to {"__repr__": ...}
    assert out["url"] == "https://example.com/p", out["url"]
    assert out["when"] == "2020-01-02T03:04:05", out["when"]


def test_parallel_matcher_instance_reusable_across_replays(tmp_path):
    """A matcher INSTANCE may be reused across replay() sessions -- the
    documented `replay(match=ParallelMatcher())` pattern. ParallelMatcher kept
    its `consumed` set on the instance and never cleared it, so a second
    byte-identical replay with the same instance spuriously raised
    DivergenceError while the stateless strict/ordered/fuzzy matchers reused
    fine. Each replay must start from a clean slate."""
    from rewind.matching import ParallelMatcher

    @rewind.tool(name="do")
    def do(x):
        return f"r{x}"

    path = tmp_path / "par.rewind"
    with rewind.record(path):
        do(1)
        do(2)

    m = ParallelMatcher()
    for i in range(3):  # reuse the SAME instance repeatedly
        with rewind.replay(path, match=m):
            assert do(1) == "r1", f"iteration {i}"
            assert do(2) == "r2", f"iteration {i}"


def test_decorated_partial_and_callable_instance_have_address_stable_names(tmp_path):
    """Wrapping a functools.partial or a callable class instance (neither has
    __name__/__qualname__) derived its Event.name from repr(fn), which embeds a
    per-process memory address -> the name and fingerprint differ across
    processes and a valid record/replay run silently diverges. The derived name
    must be address-stable (the library strips addresses everywhere else for
    exactly this reason)."""
    import functools

    def _search(provider, query):
        return f"{provider}:{query}"

    part = rewind.tool(functools.partial(_search, "pinecone"))

    class Client:
        def __call__(self, prompt):
            return "resp"

    client = rewind.llm(Client())

    path = tmp_path / "p.rewind"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.record(path):
            part(query="cats")
            client(prompt="hi")
    trace = Trace.load(path)
    assert len(trace.events) == 2
    for ev in trace.events:
        assert not re.search(r"0x[0-9a-fA-F]{4,}", ev.name), f"raw address in name: {ev.name}"


def test_redactor_output_is_recanonicalized(tmp_path):
    """A redactor's RETURN value must go back through to_jsonable. Previously a
    non-JSON-native value a redactor returned was written via json's default=repr
    -- bypassing the fidelity ladder AND the record-time warning -- so strict
    replay served a bare repr string instead of the structured response.

    (a) A lossless-capable value (bytes) the redactor returns must round-trip via
        the marker instead of being repr'd."""

    def scrub_bytes(payload):
        if isinstance(payload, dict) and payload.get("secret"):
            return {"blob": b"keep-me", "note": "[redacted]"}
        return payload

    @rewind.tool(name="fetch")
    def fetch(**kw):
        return {"secret": "sk-123", "blob": b"ignored"}

    path = tmp_path / "r.rewind"
    with rewind.record(path, redact=scrub_bytes):
        fetch(q=1)
    text = path.read_text()
    assert "__bytes_utf8__" in text and "keep-me" in text, text
    assert "b'keep-me'" not in text, "redactor bytes were repr'd, not canonicalized"
    with rewind.replay(path):
        out = fetch(q=1)
    assert out["blob"] == b"keep-me", out
    assert out["note"] == "[redacted]"


def test_redactor_output_lossy_value_warns_at_record_time(tmp_path):
    """(b) A truly non-serializable value a redactor returns must trigger the
    record-time LossySerializationWarning (previously silent -- json repr'd it
    with no warning, violating the library's 'none silent' contract)."""

    class Opaque:
        pass

    def scrub_obj(payload):
        return {"obj": Opaque(), "note": "[redacted]"}

    @rewind.llm(name="ask")
    def ask(**kw):
        return {"secret": "sk-1"}

    path = tmp_path / "r2.rewind"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with rewind.record(path, redact=scrub_obj):
            ask(q=1)
    assert any(
        issubclass(w.category, rewind.LossySerializationWarning) for w in caught
    ), "redactor's non-serializable return was recorded silently"


def test_stream_first_chunk_error_is_iterate_time_not_create_time(tmp_path):
    """A stream that OPENS ok but raises on its FIRST chunk (0 chunks consumed)
    must be recorded as an ITERATE-time error -- the consumed chunks (empty) plus
    the error in the BODY -- so replay opens the stream and raises DURING
    iteration, matching what the agent saw. Recording it as a create-time
    Event.error would make replay raise at the create() call site instead,
    escaping the agent's per-iteration try/except (control-flow divergence)."""
    from rewind.session import current_session
    from rewind.trace import STREAM_KEY, STREAM_ERROR_KEY

    err = RuntimeError("connection dropped on first chunk")
    path = tmp_path / "s.rewind"
    with rewind.record(path):
        s = current_session()
        assert s is not None
        tag, rec = s.handle_stream("llm", "chat", {"args": [], "kwargs": {}})
        assert tag == "record"
        rec.finalize(error=err)  # from iteration: the stream had opened

    ev = Trace.load(path).events[0]
    assert ev.error is None, "first-chunk failure must not be a create-time Event.error"
    assert ev.response is not None and STREAM_KEY in ev.response
    assert ev.response[STREAM_KEY] == [], "zero chunks were consumed"
    assert STREAM_ERROR_KEY in ev.response
    assert ev.response[STREAM_ERROR_KEY]["type"] == "RuntimeError"


def test_user_dict_shaped_like_bytes_marker_round_trips(tmp_path):
    """A tool that legitimately returns a dict whose SOLE key equals an internal
    bytes-marker name (or the escape key) must round-trip as that dict, not be
    silently revived to bytes on replay -- a reserved-sentinel collision. Genuine
    bytes must still revive."""
    payloads = [
        {"__bytes_utf8__": "hello world"},
        {"__bytes_hex__": "48656c6c6f"},
        {"items": [{"__bytes_utf8__": "nested"}]},
        {"__rewind_literal__": {"x": 1}},       # the escape key itself
        {"__bytes_utf8__": {"__bytes_hex__": "deadbeef"}},  # non-str value: still a dict
    ]

    @rewind.tool(name="get")
    def get(i):
        return payloads[i]

    path = tmp_path / "m.rewind"
    with rewind.record(path):
        for i in range(len(payloads)):
            get(i)
    with rewind.replay(path):
        for i, expected in enumerate(payloads):
            got = get(i)
            assert got == expected, f"payload {i} corrupted: {got!r} != {expected!r}"

    # genuine bytes must still revive to bytes
    @rewind.tool(name="raw")
    def raw():
        return {"blob": b"real-bytes", "n": 1}

    p2 = tmp_path / "b.rewind"
    with rewind.record(p2):
        raw()
    with rewind.replay(p2):
        assert raw() == {"blob": b"real-bytes", "n": 1}


def test_redactor_present_does_not_corrupt_bytes_response(tmp_path):
    """Ripple guard: recording a bytes response WITH any redactor set (even an
    identity redactor) must still round-trip to bytes. Redaction re-canonicalizes
    the redactor's output through to_jsonable, but to_jsonable also escapes
    marker-shaped user dicts -- applied to its OWN bytes marker (produced by the
    first canonicalization pass) that escape must NOT fire, or the bytes double-
    escape and replay as a marker dict instead of bytes."""

    @rewind.tool(name="img")
    def img():
        return {"png": b"\x89PNG\r\n", "n": 1, "utf": b"hi"}

    for label, redact in [("identity", lambda v: v), ("scrub", lambda v: v), ("none", None)]:
        path = tmp_path / f"img_{label}.rewind"
        with rewind.record(path, redact=redact):
            img()
        with rewind.replay(path):
            out = img()
        assert out == {"png": b"\x89PNG\r\n", "n": 1, "utf": b"hi"}, (label, out)


def test_stream_usage_openai_cumulative_takes_last_not_first():
    """OpenAI-compatible providers that emit CUMULATIVE per-chunk usage
    (vLLM/SGLang continuous_usage_stats) grow completion_tokens each chunk. The
    accountant took the FIRST usage-bearing chunk, undercounting output tokens
    and cost. It must take the LAST (final totals), matching the Anthropic
    branch and OpenAI trailing-usage semantics. Standard OpenAI streams (usage
    only on the final chunk) are unaffected."""
    from rewind.accounting import _tokens_from_stream

    cumulative = [
        {"choices": [{"delta": {"content": "a"}}],
         "usage": {"prompt_tokens": 200, "completion_tokens": 1, "total_tokens": 201}},
        {"choices": [{"delta": {"content": "b"}}],
         "usage": {"prompt_tokens": 200, "completion_tokens": 8, "total_tokens": 208}},
        {"choices": [{"delta": {"content": "c"}}],
         "usage": {"prompt_tokens": 200, "completion_tokens": 15, "total_tokens": 215}},
    ]
    assert _tokens_from_stream(cumulative) == (200, 15)

    # standard OpenAI: usage only on the trailing choices-less chunk
    standard = [
        {"choices": [{"delta": {"content": "a"}}]},
        {"choices": [{"delta": {"content": "b"}}]},
        {"choices": [],
         "usage": {"prompt_tokens": 200, "completion_tokens": 15, "total_tokens": 215}},
    ]
    assert _tokens_from_stream(standard) == (200, 15)

    # Anthropic split-usage stream still last-wins (unaffected by the OpenAI fix)
    anthropic = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 200, "output_tokens": 1}}},
        {"type": "message_delta", "usage": {"output_tokens": 8}},
        {"type": "message_delta", "usage": {"output_tokens": 15}},
    ]
    assert _tokens_from_stream(anthropic) == (200, 15)


def test_nested_session_resets_provider_depth(tmp_path):
    """A rewind session opened while an OUTER patched-provider call is on the
    stack (_provider_depth>0, e.g. a rewind-backed cache installed as an httpx
    transport under a client being recorded) must reset provider depth on entry,
    so the INNER session's own provider calls are intercepted. Otherwise the
    depth guard mistakes them for already-captured nested provider calls: an
    inner replay goes LIVE (wrong data) or an inner record silently drops the
    event."""
    from rewind.session import intercept, _provider_depth

    calls = {"n": 0}

    def live():
        calls["n"] += 1
        return "LIVE"

    tok = _provider_depth.set(1)  # pretend an outer provider call is live
    try:
        path = tmp_path / "nested.rewind"
        with rewind.record(path):
            got = intercept("llm", "inner", {"m": 1}, live, provider=True)
        assert got == "LIVE"
        assert len(Trace.load(path).events) == 1, "inner provider call was dropped"
        # outer depth is restored after the inner session exits
        assert _provider_depth.get() == 1
    finally:
        _provider_depth.reset(tok)


def test_trace_meta_save_load_is_idempotent(tmp_path):
    """Trace.load -> dump must be idempotent for header meta. header() re-ran
    to_jsonable(meta) with escaping on EVERY dump, so a marker-shaped (or
    bytes-derived) meta sub-dict gained another __rewind_literal__ layer each
    save -> structural drift and unbounded file growth. meta is never revived
    (from_jsonable applies only to event responses), so the escape is pointless
    and harmful there; header canonicalizes meta without escaping."""
    p = tmp_path / "t.rewind"
    with rewind.record(p, meta={"tag": {"__bytes_utf8__": "x"}, "blob": b"data", "n": 1}):
        pass

    t = Trace.load(p)
    m0 = t.meta
    sizes = []
    for i in range(5):
        t.dump(p)
        sizes.append(p.stat().st_size)
        t = Trace.load(p)
        assert t.meta == m0, f"meta drifted on cycle {i}: {t.meta} != {m0}"
    assert len(set(sizes)) == 1, f"header grew across dumps: {sizes}"


def test_tui_detail_lines_tolerates_non_numeric_duration():
    """The TUI expanded-detail view must not crash on a foreign/hand-edited
    trace whose display-only duration_ms is a non-number. Trace.load accepts it
    (only seq/kind/name/fingerprint are validated), and cli.py coerces it via
    _ms() in every other render path; this one TUI site must too, or expanding
    the event raises an uncaught ValueError and dumps a traceback."""
    from rewind.tui import detail_lines
    from rewind.trace import Event
    ev = Event(seq=0, kind="llm", name="ask", fingerprint="f",
               request={"q": 1}, response={"a": 2})
    ev.duration_ms = "NOT_A_NUMBER"  # type: ignore[assignment]
    lines = detail_lines(ev, total=1, expanded=True, width=80)  # must not raise
    assert any("ms" in ln for ln in lines)


def test_pytest_plugin_param_id_encoding_is_injective():
    """Distinct parametrization ids must map to DISTINCT trace filenames. The
    old '/'->'_' + '\\'->'_' substitution was lossy: 'dir/file' and 'dir_file'
    both became 'dir_file', so one param's golden silently clobbered the other's
    under --rewind-record (and diverged on replay). The encoding must be
    injective and filesystem-safe."""
    from rewind.pytest_plugin import _safe_param_id

    ids = ["dir/file", "dir_file", "dir\\file", "a%2Fb", "us-east-1", "x y", "a[b]"]
    encoded = [_safe_param_id(i) for i in ids]
    assert len(set(encoded)) == len(ids), dict(zip(ids, encoded))
    for e in encoded:  # no path separators survive
        assert "/" not in e and "\\" not in e, e
    assert _safe_param_id("us-east-1") == "us-east-1"  # common ids stay readable


# -- revival degrade must be loud (once), never a silent dict ----------------


def test_revive_fallback_to_dict_warns_once():
    """When replay can't rebuild a recorded payload into its SDK type (SDK
    missing, or its internals moved), the dict fallback must WARN naming
    rewind -- once per label, so a broken chunk reviver doesn't warn per
    chunk -- instead of letting the framework crash on a mystery dict."""
    import rewind.integrations as integrations

    integrations._REVIVE_FALLBACK_WARNED.discard("mcp NoSuchTypeXYZ")
    with pytest.warns(rewind.ReviveFallbackWarning, match="NoSuchTypeXYZ"):
        out = integrations._revive_mcp("NoSuchTypeXYZ", {"a": 1})
    assert out == {"a": 1}, "fallback must still hand back the recorded data"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a second warning would raise here
        assert integrations._revive_mcp("NoSuchTypeXYZ", {"a": 1}) == {"a": 1}


def test_revive_success_does_not_warn():
    """A successful revival (or non-dict passthrough) must stay silent."""
    import sys

    import rewind.integrations as integrations

    # Importing the REAL openai here would prime sys.modules and leak real
    # types into later tests that install fake openai modules (they expect
    # dict-fallback revival). Import inside a snapshot and evict what we added.
    modules_before = set(sys.modules)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", rewind.ReviveFallbackWarning)
            integrations._revive_mcp("CallToolResult", "not-a-dict")  # passthrough
            pytest.importorskip("openai")
            from openai.types.chat import ChatCompletion

            out = integrations._construct_openai(
                ChatCompletion,
                {"id": "c1", "object": "chat.completion", "created": 0,
                 "model": "gpt-4o", "choices": []},
            )
        assert not isinstance(out, dict), "lenient construct_type should succeed"
    finally:
        for name in set(sys.modules) - modules_before:
            if name == "openai" or name.startswith("openai."):
                sys.modules.pop(name, None)


def test_lossy_dict_key_warns_at_record_time():
    """A dict KEY that degrades to its repr is the same fidelity loss as a
    value that does -- it must warn at record time, not silently stringify."""

    class Odd:
        pass

    with pytest.warns(rewind.LossySerializationWarning):
        out = to_jsonable({Odd(): "v"})
    (only_key,) = out.keys()
    assert "Odd" in only_key

    # Keys that canonicalize losslessly stay silent: ints and frozensets have
    # exact canonical forms (str digits / sorted-list JSON).
    with warnings.catch_warnings():
        warnings.simplefilter("error", rewind.LossySerializationWarning)
        to_jsonable({1: "a"})
        to_jsonable({frozenset({"x", "y"}): "b"})


def test_install_patch_is_thread_safe():
    """Two threads patching the same target concurrently must not both capture
    'the original' -- the loser would capture the winner's wrapper, double-wrap,
    and leak interception after the last unpatch. The wrapper must be built
    exactly once and the true original restored at refcount zero."""
    import threading

    from rewind.integrations import _install_patch

    class Target:
        @staticmethod
        def fn():
            return "original"

    original = Target.fn
    builds = []
    undos = []
    undos_lock = threading.Lock()
    start = threading.Barrier(8)

    def build_wrapper(orig):
        builds.append(orig)

        def wrapper():
            return f"wrapped({orig()})"

        return wrapper

    def patch_once():
        start.wait()
        undo = _install_patch(Target, "fn", build_wrapper)
        with undos_lock:
            undos.append(undo)

    threads = [threading.Thread(target=patch_once) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(builds) == 1, f"wrapper built {len(builds)} times"
    assert builds[0] is original, "a wrapper was captured as 'the original'"
    assert Target.fn() == "wrapped(original)"

    for undo in undos:
        undo()
    assert Target.fn is original, "original not restored after last unpatch"


# -- patch-time SDK self-checks -----------------------------------------------


def test_missing_surface_warns_patch_gap_once():
    """A namespace that imported fine but lacks an expected class/method must
    warn AT PATCH TIME (once per gap) -- a moved SDK is discovered before a
    run, not silently mid-run."""
    from rewind.integrations import (
        _PATCH_GAP_WARNED,
        _install_surface,
        _Surface,
    )

    surface = _Surface(event_name="fake.gap.create", revive=lambda d, kw: d)
    _PATCH_GAP_WARNED.discard("fake.gap.create:create:sync")

    undos: list = []
    with pytest.warns(rewind.PatchGapWarning, match="fake gap surface"):
        _install_surface(undos, None, "create", surface, is_async=False,
                         gap="fake gap surface")
    assert undos == []  # nothing installed

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a second warning would raise
        _install_surface(undos, None, "create", surface, is_async=False,
                         gap="fake gap surface")


def test_missing_surface_without_gap_label_stays_silent():
    """gap=None marks expected old-SDK absences: no warning, no install."""
    from rewind.integrations import _install_surface, _Surface

    surface = _Surface(event_name="fake.old.create", revive=lambda d, kw: d)
    with warnings.catch_warnings():
        warnings.simplefilter("error", rewind.PatchGapWarning)
        _install_surface([], None, "create", surface, is_async=False)


def test_revival_canary_warns_when_construct_type_missing():
    from rewind.integrations import _PATCH_GAP_WARNED, _check_revival_canary

    _PATCH_GAP_WARNED.discard("fakeprov:construct_type")
    with pytest.warns(rewind.PatchGapWarning, match="construct_type"):
        _check_revival_canary("fakeprov", "no.such.models.module")


def test_intact_sdk_patches_without_gap_warnings():
    """The installed (real) SDKs must produce zero PatchGapWarnings -- the
    self-check exists for MOVED layouts, not for supported versions."""
    import sys

    modules_before = set(sys.modules)
    try:
        pytest.importorskip("openai")
        with warnings.catch_warnings():
            warnings.simplefilter("error", rewind.PatchGapWarning)
            unpatch = rewind.patch_openai()
            unpatch()
            unpatch2 = rewind.patch_anthropic()
            unpatch2()
    finally:
        for name in set(sys.modules) - modules_before:
            if name.split(".")[0] in ("openai", "anthropic"):
                sys.modules.pop(name, None)


def test_patch_litellm_invokes_embedding_canary():
    """patch_litellm() must itself call a canary for litellm.EmbeddingResponse
    -- every OTHER provider ends its patcher with such a call (openai,
    anthropic, cohere, mistral, gemini); litellm's embedding surfaces were
    added without one. Proven by SPYING on the call, not just exercising the
    canary helper in isolation (which already worked before this fix and
    would pass regardless of whether patch_litellm wires it up)."""
    pytest.importorskip("litellm")
    import rewind.integrations as integrations

    calls = []
    original = integrations._check_type_canary

    def spy(provider, module, type_name):
        calls.append((provider, module, type_name))
        return original(provider, module, type_name)

    integrations._check_type_canary = spy
    try:
        unpatch = rewind.patch_litellm()
        unpatch()
    finally:
        integrations._check_type_canary = original

    assert ("litellm", "litellm", "EmbeddingResponse") in calls, (
        "patch_litellm() did not canary-check litellm.EmbeddingResponse"
    )


def test_litellm_embedding_canary_warns_when_type_missing():
    """Direct unit check that the canary call patch_litellm() makes actually
    warns when the type is gone (mirrors test_revival_canary_warns_when_
    construct_type_missing for the other provider families)."""
    from rewind.integrations import _PATCH_GAP_WARNED, _check_type_canary

    _PATCH_GAP_WARNED.discard("litellm:type:no.such.module.EmbeddingResponse")
    with pytest.warns(rewind.PatchGapWarning, match="EmbeddingResponse"):
        _check_type_canary("litellm", "no.such.module", "EmbeddingResponse")


def test_litellm_embedding_canary_silent_on_intact_sdk():
    """The real installed litellm DOES have EmbeddingResponse -- patch_litellm()
    must stay silent (the canary exists for MOVED layouts, not supported
    ones)."""
    pytest.importorskip("litellm")
    with warnings.catch_warnings():
        warnings.simplefilter("error", rewind.PatchGapWarning)
        unpatch = rewind.patch_litellm()
    unpatch()
