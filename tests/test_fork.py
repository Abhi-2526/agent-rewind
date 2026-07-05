"""Time travel: replay history up to `at`, then go live with an intervention."""

from __future__ import annotations

import pytest

import rewind
from rewind.mock import NeverCalled

from conftest import Backend, make_agent


@pytest.fixture
def recorded(trace_path):
    # Recorded run: llm -> tool -> llm -> tool -> llm  (5 events, seq 0..4)
    script = ["TOOL:step1", "TOOL:step2", "FINAL:original ending"]
    backend = Backend(rewind.ScriptedLLM(script))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        original = agent("task")
    return trace_path, original


def test_fork_prefix_from_trace_suffix_live(recorded):
    trace_path, original = recorded
    # New live behavior from step 4 (the last llm call): different ending.
    live = rewind.ScriptedLLM(["FINAL:patched ending"])
    backend = Backend(live)
    agent = make_agent(backend)

    with rewind.fork(trace_path, at=4) as session:
        result = agent("task")

    assert result["final"] == "FINAL:patched ending"
    assert original["final"] == "FINAL:original ending"
    # Exactly one live call: the fork suffix. Prefix came from the trace.
    assert len(live.calls) == 1
    assert len(session.new_events) == 1
    assert session.new_events[0].live is True
    assert session.new_events[0].seq == 4


def test_fork_at_zero_is_fully_live(recorded):
    trace_path, _ = recorded
    live = rewind.ScriptedLLM(["FINAL:immediately new"])
    backend = Backend(live)
    agent = make_agent(backend)
    with rewind.fork(trace_path, at=0):
        result = agent("task")
    assert result["final"] == "FINAL:immediately new"
    assert len(live.calls) == 1


def test_fork_at_end_is_fully_replayed(recorded):
    trace_path, original = recorded
    backend = Backend(NeverCalled())
    agent = make_agent(backend)
    with rewind.fork(trace_path, at=5):
        result = agent("task")
    assert result == original


def test_fork_point_out_of_range(recorded):
    trace_path, _ = recorded
    with pytest.raises(ValueError, match="out of range"):
        with rewind.fork(trace_path, at=99):
            pass


def test_fork_save_as_produces_replayable_trace(recorded, tmp_path):
    """A saved fork = shared prefix + live suffix, replayable from step 0,
    with provenance in the header."""
    trace_path, _ = recorded
    forked_path = tmp_path / "forked.rewind"

    live = rewind.ScriptedLLM(["FINAL:patched ending"])
    backend = Backend(live)
    agent = make_agent(backend)
    with rewind.fork(trace_path, at=4, save_as=forked_path):
        agent("task")

    forked = rewind.Trace.load(forked_path)
    assert len(forked) == 5
    assert forked.meta["forked_from"]["at"] == 4

    # The forked trace must itself replay, fully offline.
    backend.impl = NeverCalled()
    with rewind.replay(forked_path, match="ordered"):
        result = agent("task")
    assert result["final"] == "FINAL:patched ending"
