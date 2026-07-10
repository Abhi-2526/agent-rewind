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
