"""Divergence detection: the error IS the feature."""

from __future__ import annotations

import pytest

import rewind
from rewind.matching import ReplayDriftWarning
from rewind.mock import NeverCalled

from conftest import Backend, make_agent


@pytest.fixture
def recorded(trace_path):
    backend = Backend(rewind.ScriptedLLM(["TOOL:q1", "FINAL:done"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("original task")
    return trace_path


def test_strict_raises_on_changed_prompt(recorded):
    backend = Backend(NeverCalled())
    agent = make_agent(backend)
    with pytest.raises(rewind.DivergenceError) as exc_info:
        with rewind.replay(recorded, match="strict"):
            agent("DIFFERENT task")  # prompt drift -> fingerprint mismatch at step 0
    err = exc_info.value
    assert err.step == 0
    assert "recorded" in str(err) and "incoming" in str(err)  # diff is rendered
    assert "original task" in str(err) and "DIFFERENT task" in str(err)


def test_ordered_warns_but_serves(recorded):
    backend = Backend(NeverCalled())
    agent = make_agent(backend)
    with pytest.warns(ReplayDriftWarning):
        with rewind.replay(recorded, match="ordered"):
            result = agent("DIFFERENT task")
    assert result["final"] == "FINAL:done"


def test_control_flow_change_is_divergence_even_in_ordered(recorded):
    """Ordered tolerates payload drift, never kind/name drift."""

    @rewind.tool(name="agent.search")
    def search(query: str):
        raise AssertionError("must be served from trace")

    with pytest.raises(rewind.DivergenceError, match="control flow"):
        with rewind.replay(recorded, match="ordered"):
            search("q1")  # trace expects an llm call first, we made a tool call


def test_run_longer_than_recording_is_divergence(recorded):
    backend = Backend(NeverCalled())

    @rewind.llm(name="agent.llm")
    def call_llm(**req):
        return backend.complete(**req)

    @rewind.tool(name="agent.search")
    def search(query: str):
        raise AssertionError("must be served from trace")

    with pytest.raises(rewind.DivergenceError, match="longer than the recording"):
        with rewind.replay(recorded, match="ordered"):
            # consume all 3 recorded events (llm, tool, llm), then ask for a 4th
            call_llm(prompt="original task")
            search("q1")
            call_llm(prompt="x")
            call_llm(prompt="one too many")


def test_unknown_match_strategy_is_a_clear_error(recorded):
    with pytest.raises(ValueError, match="unknown match strategy"):
        with rewind.replay(recorded, match="psychic"):
            pass
