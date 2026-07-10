"""Genuine multi-thread record → parallel-matcher replay, end to end.

Not the decorator toy: a PATCHED provider surface (the surface-factory fake —
same wrapper ladder as openai/anthropic/litellm) driven from a stdlib
ThreadPoolExecutor via patch_thread_pool(), with non-stream and STREAM calls
interleaved and completion order left to the scheduler. The trace must come
out one-event-per-logical-call with contiguous seqs, and replay fully offline
under match="parallel" with every event served.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

import rewind
from test_surface_factory import FakeCompletions, patch_fakeprov


@pytest.fixture
def patched_threaded():
    FakeCompletions.live_calls = 0
    FakeCompletions.fail_stream_after = None
    unpatch_provider = patch_fakeprov()
    unpatch_pool = rewind.patch_thread_pool()
    try:
        yield
    finally:
        unpatch_pool()
        unpatch_provider()


def _work(i: int) -> str:
    """One worker task: even i -> plain call, odd i -> stream consumed here."""
    client = FakeCompletions()
    if i % 2 == 0:
        resp = client.create(model="fake-1", prompt=f"task-{i}")
        text = resp.text if hasattr(resp, "text") else resp["text"]
        return f"{i}:{text}"
    chunks = client.create(model="fake-1", prompt=f"task-{i}", stream=True)
    joined = "".join(c.delta if hasattr(c, "delta") else c["delta"] for c in chunks)
    return f"{i}:{joined}"


def test_threadpool_record_then_parallel_replay(patched_threaded, tmp_path):
    path = tmp_path / "threads.rewind"
    n = 8

    with rewind.record(path):
        with ThreadPoolExecutor(max_workers=4) as pool:
            recorded = sorted(pool.map(_work, range(n)))
    assert len(recorded) == n
    assert FakeCompletions.live_calls == n

    trace = rewind.Trace.load(path)
    assert len(trace) == n, "one event per logical call, streams included"
    assert [e.seq for e in trace.events] == list(range(n)), "contiguous seqs"
    stream_events = [
        e for e in trace.events
        if isinstance(e.response, dict) and "__rewind_stream__" in e.response
    ]
    assert len(stream_events) == n // 2

    # Replay from threads again: completion order differs run to run, so serve
    # by identity — and require every recorded event to be delivered.
    live_before = FakeCompletions.live_calls
    with rewind.replay(path, match="parallel", require_full_consumption=True):
        with ThreadPoolExecutor(max_workers=4) as pool:
            replayed = sorted(pool.map(_work, range(n)))
    assert FakeCompletions.live_calls == live_before, "replay stayed offline"

    # Same logical results; plain calls come back as the revive() type.
    assert [r.split(":", 1)[0] for r in replayed] == [
        r.split(":", 1)[0] for r in recorded
    ]
    assert all(r.endswith("live-answer") for r in replayed if int(r[0]) % 2 == 0)
    assert all(r.endswith("hello") for r in replayed if int(r[0]) % 2 == 1)


def test_threadpool_without_patch_warns_and_skips(tmp_path):
    """Without patch_thread_pool the worker context is empty: the call runs
    live and un-recorded, and rewind says so (ThreadlessCallWarning) — the
    documented failure mode, pinned here at the patched-provider level."""
    FakeCompletions.live_calls = 0
    unpatch_provider = patch_fakeprov()
    try:
        path = tmp_path / "bare.rewind"
        with pytest.warns(rewind.ThreadlessCallWarning):
            with rewind.record(path):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(_work, range(2)))
        assert len(rewind.Trace.load(path)) == 0  # nothing captured
        assert FakeCompletions.live_calls == 2  # calls really ran, live
    finally:
        unpatch_provider()
