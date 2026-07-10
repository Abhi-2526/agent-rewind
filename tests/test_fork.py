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


# -- fork boundary must hold for non-positional matchers (round 2) ----------


def _record_distinct(trace_path, reqs):
    """Record one tool call per request value; returns recorded responses."""
    import rewind as _r

    @_r.tool(name="t")
    def t(q):
        return f"REC:{q}"

    with _r.record(trace_path):
        for q in reqs:
            t(q)
    return trace_path


def test_fork_parallel_does_not_serve_beyond_boundary(trace_path):
    """A pre-fork call whose payload matches a recorded event with seq >= at
    must go LIVE, not be served that stale post-fork response."""
    import rewind

    _record_distinct(trace_path, ["a", "b", "c", "d"])  # seq 0..3

    live = []

    @rewind.tool(name="t")
    def t(q):
        live.append(q)
        return f"LIVE:{q}"

    # fork at=2: prefix is {a,b}. Call 'c' first — 'c' is recorded at seq 2
    # (beyond the boundary), so it must be regenerated live, not served REC:c.
    with rewind.fork(trace_path, at=2, match="parallel"):
        out = t("c")
    assert out == "LIVE:c", f"served stale post-fork response: {out}"
    assert live == ["c"]


def test_fork_parallel_prefix_call_never_goes_live(trace_path):
    """Serving a prefix event out of order must not push a later in-prefix
    call to a live (billable) call."""
    import rewind

    _record_distinct(trace_path, ["a", "b", "c", "d"])  # seq 0..3

    live = []

    @rewind.tool(name="t")
    def t(q):
        live.append(q)
        return f"LIVE:{q}"

    # fork at=2: prefix {a(0), b(1)}. Call 'b' then 'a' — both are in-prefix and
    # must be served from the trace; neither should go live.
    with rewind.fork(trace_path, at=2, match="parallel"):
        r_b = t("b")
        r_a = t("a")
    assert r_b == "REC:b" and r_a == "REC:a", (r_b, r_a)
    assert live == [], f"an in-prefix call went live: {live}"


def test_fork_parallel_unmatched_prefix_call_goes_live_not_crash(trace_path):
    """If the forked agent makes a call that isn't in the prefix, it must go
    live, not raise DivergenceError."""
    import rewind

    _record_distinct(trace_path, ["a", "b", "c", "d"])  # seq 0..3

    live = []

    @rewind.tool(name="t")
    def t(q):
        live.append(q)
        return f"LIVE:{q}"

    with rewind.fork(trace_path, at=2, match="parallel"):
        r_a = t("a")          # in prefix -> served
        r_new = t("brand-new")  # not in prefix -> must go live, not crash
    assert r_a == "REC:a"
    assert r_new == "LIVE:brand-new"
    assert live == ["brand-new"]


def test_fork_fuzzy_does_not_serve_beyond_boundary(trace_path):
    """Fuzzy fork must not look past the boundary into post-fork events."""
    import warnings
    import rewind

    _record_distinct(trace_path, ["alpha", "beta", "gamma", "delta"])  # seq 0..3

    live = []

    @rewind.tool(name="t")
    def t(q):
        live.append(q)
        return f"LIVE:{q}"

    # fork at=1: prefix is just {alpha(0)}. Call 'gamma' (an EXACT match for the
    # post-fork event seq 2) with a high threshold 'alpha' can't meet: the
    # boundary must stop fuzzy from reaching seq 2, so the call goes live.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.fork(trace_path, at=1, match=rewind.FuzzyMatcher(threshold=0.9)):
            out = t("gamma")
    assert out == "LIVE:gamma", f"fuzzy served a post-fork event: {out}"
    assert live == ["gamma"]


def test_fork_parallel_live_suffix_seq_does_not_collide_with_prefix(trace_path, tmp_path):
    """Non-positional fork: a live-suffix call that fires while the cursor still
    lags the fork boundary must get a seq AT/after the boundary, not one that
    collides with an as-yet-unconsumed prefix event. Otherwise save_as writes a
    trace with duplicate/holed seqs that no longer replays."""
    import rewind

    _record_distinct(trace_path, ["a", "b", "c"])  # seq 0,1,2

    @rewind.tool(name="t")
    def t(q):
        return f"LIVE:{q}"

    forked = tmp_path / "forked.rewind"
    # fork at=3 (prefix {a,b,c}); serve 'a' (seq 0, cursor->1), THEN a brand-new
    # call 'x' goes live while cursor=1 < boundary=3.
    with rewind.fork(trace_path, at=3, match="parallel", save_as=forked):
        assert t("a") == "REC:a"     # served from prefix
        assert t("x") == "LIVE:x"    # new -> live, cursor still < 3

    saved = rewind.Trace.load(forked)
    seqs = [e.seq for e in saved.events]
    assert seqs == [0, 1, 2, 3], f"live-suffix seq collided/holed: {seqs}"
    assert len(seqs) == len(set(seqs)), f"duplicate seq in saved trace: {seqs}"
    # and the saved trace is itself replayable from step 0 without a warning
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rewind.Trace.load(forked)


def test_fork_rejects_non_positional_matcher_without_serve_prefix(trace_path):
    """The Matcher protocol note: a custom matcher declaring positional=False
    must provide serve_prefix() to be forkable. fork() fails at entry with the
    contract spelled out -- not mid-run with a bare AssertionError."""

    class CursorlessMatcher:
        positional = False

        def match(self, cursor, kind, name, fp, request, trace):
            raise AssertionError("never reached: fork() must reject earlier")

    backend = Backend(rewind.ScriptedLLM(["FINAL:done"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("t")

    with pytest.raises(TypeError, match="serve_prefix"):
        with rewind.fork(trace_path, at=1, match=CursorlessMatcher()):
            agent("t")
