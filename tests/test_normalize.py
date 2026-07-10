"""`normalize=` canonicalizes a request's replay IDENTITY before it is
fingerprinted, so an agent that injects volatile data (a timestamp, a fresh
UUID, a per-run id) into its prompts still replays under the default strict
matcher. Unlike `redact=` (post-fingerprint, cosmetic, record-only), `normalize`
is applied symmetrically at record AND replay and DOES change the fingerprint --
that is the whole point.
"""

from __future__ import annotations

import pytest

import rewind
from rewind.errors import DivergenceError
from rewind.mock import NeverCalled

from conftest import Backend


def _agent(backend, run_id):
    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        return backend.complete(**request)

    def run(task):
        # A volatile per-run field rides along in the request, exactly like a
        # timestamp or uuid stamped into a real agent's prompt.
        return call_llm(prompt=task, run_id=run_id)

    return run


def _strip_run_id(request):
    """Drop the volatile `run_id` from the request identity."""
    kwargs = {k: v for k, v in request["kwargs"].items() if k != "run_id"}
    return {**request, "kwargs": kwargs}


def test_volatile_field_breaks_strict_replay_without_normalize(trace_path):
    """Baseline: the volatile field makes strict replay diverge (the problem)."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:hi"]))
    with rewind.record(trace_path):
        _agent(backend, "run-AAAA")("q")

    backend.impl = NeverCalled()
    with pytest.raises(DivergenceError):
        with rewind.replay(trace_path):
            _agent(backend, "run-BBBB")("q")  # different id -> fingerprint mismatch


def test_normalize_lets_volatile_field_replay_strict_offline(trace_path):
    """The fix: with the same normalizer at record and replay, the run replays
    strictly and fully offline despite a different volatile id."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:hi"]))
    with rewind.record(trace_path, normalize=_strip_run_id):
        recorded = _agent(backend, "run-AAAA")("q")

    backend.impl = NeverCalled()  # replay must never go live
    with rewind.replay(trace_path, normalize=_strip_run_id):
        replayed = _agent(backend, "run-BBBB")("q")
    assert replayed == recorded


def test_normalize_leaves_stored_request_intact(trace_path):
    """Only the fingerprint is normalized; the stored request keeps the real
    (un-normalized) value, so the trace still shows what actually happened."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:hi"]))
    with rewind.record(trace_path, normalize=_strip_run_id):
        _agent(backend, "run-AAAA")("q")

    ev = rewind.Trace.load(trace_path).events[0]
    assert ev.request["kwargs"]["run_id"] == "run-AAAA"  # real value preserved


def test_normalize_fork_prefix_matches_then_goes_live(trace_path):
    """normalize also applies to a fork's replayed prefix, so the volatile
    field doesn't break the [0, at) match before the live suffix."""
    backend = Backend(rewind.ScriptedLLM(["TOOL:x", "FINAL:done"]))

    def two_step(backend, run_id):
        @rewind.llm(name="agent.llm")
        def call_llm(**request):
            return backend.complete(**request)

        def run(task):
            first = call_llm(prompt=task, run_id=run_id)
            second = call_llm(prompt=f"{task}|{first}", run_id=run_id)
            return second

        return run

    with rewind.record(trace_path, normalize=_strip_run_id):
        two_step(backend, "run-AAAA")("q")

    # Fork at the end (extend): whole prefix served from trace under normalize,
    # despite a different run id.
    live = Backend(rewind.ScriptedLLM([]))
    with rewind.fork(trace_path, at=2, normalize=_strip_run_id):
        out = two_step(live, "run-CCCC")("q")
    assert out == "FINAL:done"
