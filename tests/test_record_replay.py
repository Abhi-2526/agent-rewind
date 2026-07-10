"""Core contract: record a run, replay it offline, get the identical run."""

from __future__ import annotations

import pytest

import rewind
from rewind.mock import NeverCalled

from conftest import Backend, make_agent


def test_record_then_replay_offline(trace_path):
    script = ["TOOL:cats", "TOOL:dogs", "FINAL:cats and dogs are pets"]
    backend = Backend(rewind.ScriptedLLM(script))
    agent = make_agent(backend)

    with rewind.record(trace_path):
        recorded = agent("pets?")

    # Prove replay is fully offline: any live call must explode.
    backend.impl = NeverCalled()
    with rewind.replay(trace_path):
        replayed = agent("pets?")

    assert replayed == recorded
    trace = rewind.Trace.load(trace_path)
    assert len(trace) == 5  # 3 llm calls + 2 tool calls
    assert [e.kind for e in trace] == ["llm", "tool", "llm", "tool", "llm"]


def test_replay_twice_is_idempotent(trace_path):
    backend = Backend(rewind.ScriptedLLM(["FINAL:42"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        first = agent("meaning?")

    backend.impl = NeverCalled()
    with rewind.replay(trace_path):
        second = agent("meaning?")
    with rewind.replay(trace_path):
        third = agent("meaning?")
    assert first == second == third


def test_recorded_exception_replays_as_replayed_error(trace_path):
    backend = Backend(rewind.ScriptedLLM(["TOOL:x", RuntimeError("provider on fire")]))
    agent = make_agent(backend)

    with pytest.raises(RuntimeError, match="provider on fire"):
        with rewind.record(trace_path):
            agent("doomed")

    backend.impl = NeverCalled()
    with pytest.raises(rewind.ReplayedError) as exc_info:
        with rewind.replay(trace_path):
            agent("doomed")
    assert exc_info.value.original_type == "RuntimeError"
    assert "provider on fire" in exc_info.value.original_message
    assert exc_info.value.step == 2  # llm, tool, then the failing llm call


def test_no_session_means_passthrough():
    """Outside record/replay, wrapped functions behave exactly as unwrapped."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:plain"]))
    agent = make_agent(backend)
    assert agent("x")["final"] == "FINAL:plain"


def test_crash_during_recording_leaves_usable_trace(trace_path):
    """The half-finished trace of a crashed run is exactly what we debug with."""
    backend = Backend(rewind.ScriptedLLM(["TOOL:a", ValueError("dead")]))
    agent = make_agent(backend)
    with pytest.raises(ValueError):
        with rewind.record(trace_path):
            agent("crash")

    trace = rewind.Trace.load(trace_path)
    assert len(trace) == 3
    # The error record carries the class provenance (module/qualname) so replay
    # can raise an exception catchable as the original class.
    err = trace.events[-1].error
    assert err["type"] == "ValueError"
    assert err["message"] == "dead"
    assert err["module"] == "builtins"
    assert err["qualname"] == "ValueError"


def test_replay_warns_on_unconsumed_events(trace_path):
    backend = Backend(rewind.ScriptedLLM(["TOOL:a", "FINAL:done"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("t")

    # A "shorter" agent that stops after one llm call:
    @rewind.llm(name="agent.llm")
    def only_first_call(**req):
        raise AssertionError("should be served from trace")

    with pytest.warns(rewind.UnconsumedEventsWarning):
        with rewind.replay(trace_path):
            only_first_call(prompt="t")


def test_async_record_and_replay(trace_path):
    import asyncio

    backend = Backend(rewind.ScriptedLLM(["FINAL:async works"]))

    @rewind.llm(name="agent.llm")
    async def call_llm(**req):
        return backend.complete(**req)

    async def run_agent():
        return await call_llm(prompt="hi")

    with rewind.record(trace_path):
        recorded = asyncio.run(run_agent())

    backend.impl = NeverCalled()
    with rewind.replay(trace_path):
        replayed = asyncio.run(run_agent())

    assert recorded == replayed == "FINAL:async works"


def test_concurrent_async_record_replays_strictly(trace_path):
    """Regression: concurrent async calls finish out of start order, so events
    hit the file in completion order. Load must restore seq order or a healthy
    unchanged run fails strict replay."""
    import asyncio

    @rewind.llm
    async def call(x):
        await asyncio.sleep(0.05 if x == "first" else 0.0)  # first finishes last
        return f"answer-{x}"

    async def run():
        return await asyncio.gather(call("first"), call("second"))

    with rewind.record(trace_path):
        live = asyncio.run(run())

    trace = rewind.Trace.load(trace_path)
    assert [e.seq for e in trace.events] == [0, 1], "load must sort by seq"
    assert trace.events[0].request["args"] == ["first"]

    with rewind.replay(trace_path):  # strict: must not diverge
        replayed = asyncio.run(run())
    assert replayed == live
