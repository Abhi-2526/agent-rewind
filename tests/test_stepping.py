"""Live debugging hooks: on_step callbacks and break_at breakpoints."""

from __future__ import annotations

import sys

import rewind
from rewind.mock import NeverCalled

from conftest import Backend, make_agent


def _record(trace_path):
    backend = Backend(rewind.ScriptedLLM(["TOOL:alpha", "TOOL:beta", "FINAL:done"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("task")
    return trace_path  # events: 0 llm, 1 tool, 2 llm, 3 tool, 4 llm


def test_on_step_sees_every_served_event(trace_path):
    _record(trace_path)
    backend = Backend(NeverCalled())
    agent = make_agent(backend)

    seen: list[tuple[int, str]] = []
    with rewind.replay(trace_path, on_step=lambda ev: seen.append((ev.seq, ev.kind))):
        agent("task")
    assert seen == [(0, "llm"), (1, "tool"), (2, "llm"), (3, "tool"), (4, "llm")]


def test_break_at_pauses_mid_flight(trace_path, monkeypatch):
    """breakpoint() fires exactly once, at step K, while the agent is live."""
    _record(trace_path)
    backend = Backend(NeverCalled())
    agent = make_agent(backend)

    hits: list[int] = []

    def fake_debugger(*a, **k):
        # The session cursor proves the agent is paused mid-run, not after.
        s = rewind.current_session()
        assert s is not None
        hits.append(s.cursor)

    monkeypatch.setattr(sys, "breakpointhook", fake_debugger)
    with rewind.replay(trace_path, break_at=2):
        result = agent("task")
    assert hits == [3]  # paused once, right after step 2 was served
    assert result["final"] == "FINAL:done"


def test_break_at_valid_but_unreached_step_never_fires(trace_path, monkeypatch):
    """A breakpoint at an in-range step the run never reaches stays silent."""
    import warnings

    _record(trace_path)  # 5 events (steps 0..4)

    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        return NeverCalled().complete(**request)

    def boom(*a, **k):
        raise AssertionError("breakpoint fired for an unreached step")

    monkeypatch.setattr(sys, "breakpointhook", boom)
    # Break at step 4, but make only the first call: step 4 is never served.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.replay(trace_path, break_at=4):
            call_llm(prompt="task")  # serves step 0 only


def test_on_step_runs_outside_session_lock(trace_path):
    """Regression: on_step (and break_at's debugger pause, which shares the
    delivery path) must not hold the session lock -- a slow callback or an
    hour-long debugger pause would otherwise freeze every other thread's
    calls mid-replay. Probed from another thread, which can never re-enter
    an RLock held here."""
    import threading

    _record(trace_path)
    backend = Backend(NeverCalled())
    agent = make_agent(backend)

    probe_results = []

    def on_step(ev):
        s = rewind.current_session()
        got = {}

        def probe():
            acquired = s._lock.acquire(blocking=False)
            got["acquired"] = acquired
            if acquired:
                s._lock.release()

        th = threading.Thread(target=probe)
        th.start()
        th.join()
        probe_results.append(got["acquired"])

    with rewind.replay(trace_path, on_step=on_step):
        agent("task")

    assert probe_results and all(probe_results), (
        "session lock was held during on_step"
    )
