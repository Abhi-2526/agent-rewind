"""Lazy trace loading (Trace.open): skeleton in memory, bodies on demand.

replay()/fork() and the CLI open traces this way now, so most behavior is
pinned by the whole existing suite running through it. These tests pin the
lazy-specific contracts: equivalence with eager load, the hydration bound
that keeps ParallelMatcher O(served) instead of O(N^2), and crash-tolerance
warnings surviving the skeleton scan.
"""

from __future__ import annotations

import warnings

import pytest

import rewind
from rewind.trace import EventMeta, LazyEventList, Trace


def _record_n(trace_path, n=10):
    @rewind.llm(name="llm")
    def call(prompt):
        return f"resp:{prompt}"

    with rewind.record(trace_path):
        for i in range(n):
            call(prompt=f"step-{i}")
    return trace_path


def test_open_and_load_see_identical_events(trace_path):
    _record_n(trace_path, 10)
    eager = Trace.load(trace_path)
    lazy = Trace.open(trace_path)

    assert isinstance(lazy.events, LazyEventList)
    assert len(lazy) == len(eager) == 10
    assert lazy.version == eager.version and lazy.meta == eager.meta
    # index, negative index, slice, iterate — all equal to the eager view
    assert lazy.events[3].to_dict() == eager.events[3].to_dict()
    assert lazy.events[-1].to_dict() == eager.events[-1].to_dict()
    assert [e.seq for e in lazy.events[2:5]] == [2, 3, 4]
    assert [e.to_dict() for e in lazy] == [e.to_dict() for e in eager]
    # the skeleton carries exactly the matching-relevant fields
    m = lazy.metas[0]
    assert isinstance(m, EventMeta)
    assert (m.seq, m.kind, m.name) == (0, "llm", "llm")
    assert m.fingerprint == eager.events[0].fingerprint


def test_parallel_replay_hydrates_only_served_events(trace_path, monkeypatch):
    """THE lazy guarantee: identity matching scans skeletons, so a parallel
    replay of N events hydrates ~N bodies total (one per serve) — not the
    O(N^2) a per-call scan over hydrating events would cost."""
    n = 60
    _record_n(trace_path, n)

    calls = {"hydrate": 0}
    real = LazyEventList._hydrate

    def counting(self, i):
        calls["hydrate"] += 1
        return real(self, i)

    monkeypatch.setattr(LazyEventList, "_hydrate", counting)

    @rewind.llm(name="llm")
    def call(prompt):
        raise AssertionError("must be served from the trace")

    with rewind.replay(trace_path, match="parallel", require_full_consumption=True):
        for i in reversed(range(n)):  # worst-case order for a positional scan
            assert call(prompt=f"step-{i}") == f"resp:step-{i}"

    assert calls["hydrate"] <= n + 5, (
        f"parallel replay hydrated {calls['hydrate']} times for {n} events — "
        f"the matcher is scanning bodies instead of metas"
    )


def test_all_matchers_replay_through_lazy_traces(trace_path):
    _record_n(trace_path, 5)

    @rewind.llm(name="llm")
    def call(prompt):
        raise AssertionError("live call during replay")

    for match in ("strict", "ordered", "parallel", "fuzzy"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rewind.replay(trace_path, match=match, require_full_consumption=True):
                for i in range(5):
                    assert call(prompt=f"step-{i}") == f"resp:step-{i}"


def test_lazy_open_preserves_torn_tail_and_seq_gap_warnings(tmp_path):
    header = '{"rewind_format":1,"created_at":0,"meta":{}}\n'
    ev = ('{"seq":%d,"kind":"llm","name":"m","fingerprint":"f%d",'
          '"request":{},"response":"r"}\n')

    torn = tmp_path / "torn.rewind"
    torn.write_text(header + ev % (0, 0) + (ev % (1, 1))[:-25])  # tear line 2
    with pytest.warns(UserWarning, match="truncated final line"):
        t = Trace.open(torn)
    assert len(t) == 1 and t.events[0].seq == 0

    gap = tmp_path / "gap.rewind"
    gap.write_text(header + ev % (0, 0) + ev % (2, 2))  # seq 1 missing
    with pytest.warns(UserWarning, match="not contiguous"):
        Trace.open(gap)

    corrupt = tmp_path / "corrupt.rewind"
    corrupt.write_text(header + "[1,2,3]\n" + ev % (1, 1))
    with pytest.raises(rewind.TraceFormatError, match="corrupt event line"):
        Trace.open(corrupt)


def test_lazy_open_of_externalized_trace_revives_blobs(trace_path):
    big = "b" * 50_000

    @rewind.tool(name="t")
    def t(doc):
        return {"echo": doc}

    with rewind.record(trace_path, externalize=1_000):
        t(doc=big)

    lazy = Trace.open(trace_path)
    assert lazy.blobs_threshold == 1_000 and lazy.blob_dir is not None
    with rewind.replay(trace_path):
        assert t(doc=big) == {"echo": big}


def test_lazy_iteration_is_streaming_not_materializing(trace_path):
    """Iterating (what `rewind stats` does) must keep at most the LRU window
    hydrated, not the whole list."""
    _record_n(trace_path, 300)
    lazy = Trace.open(trace_path)
    lst = lazy.events
    assert isinstance(lst, LazyEventList)
    count = sum(1 for _ in lst)
    assert count == 300
    assert len(lst._cache) <= 64  # bounded by the LRU, not the trace


# -- gzip compaction (rewind compact) ------------------------------------------


def test_compact_round_trips_and_loads_transparently(trace_path, tmp_path, capsys):
    from rewind.cli import main

    _record_n(trace_path, 8)
    assert main(["compact", str(trace_path)]) == 0
    out = capsys.readouterr().out
    assert "smaller" in out
    gz = str(trace_path) + ".gz"

    # Loads transparently (eagerly -- no random access into gzip)...
    t = Trace.open(gz)
    assert isinstance(t.events, list)  # eager fallback
    assert [e.to_dict() for e in t] == [e.to_dict() for e in Trace.load(trace_path)]

    # ...and replays + stats work straight off the .gz.
    @rewind.llm(name="llm")
    def call(prompt):
        raise AssertionError("live call during replay")

    with rewind.replay(gz, require_full_consumption=True):
        for i in range(8):
            assert call(prompt=f"step-{i}") == f"resp:step-{i}"
    assert main(["stats", gz]) == 0
    capsys.readouterr()


def test_compact_refuses_double_compaction_and_garbage(trace_path, tmp_path, capsys):
    from rewind.cli import main

    _record_n(trace_path, 2)
    assert main(["compact", str(trace_path)]) == 0
    capsys.readouterr()
    assert main(["compact", str(trace_path) + ".gz"]) == 2
    assert "already gzip-compacted" in capsys.readouterr().err

    garbage = tmp_path / "junk.rewind"
    garbage.write_text("not a trace\n")
    assert main(["compact", str(garbage)]) == 2  # validated before archiving
    capsys.readouterr()


def test_compacted_v2_trace_keeps_resolving_blobs(trace_path, capsys):
    from rewind.cli import main
    from rewind.trace import blob_dir_for

    big = "c" * 40_000

    @rewind.tool(name="t")
    def t(doc):
        return {"echo": doc}

    with rewind.record(trace_path, externalize=1_000):
        t(doc=big)
    assert main(["compact", str(trace_path)]) == 0
    capsys.readouterr()

    gz = str(trace_path) + ".gz"
    # run.rewind.gz resolves against run.rewind.blobs -- no dir duplication.
    assert blob_dir_for(gz) == blob_dir_for(trace_path)
    with rewind.replay(gz):
        assert t(doc=big) == {"echo": big}
