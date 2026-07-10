"""Scale characterization: where the whole-trace-in-RAM design actually is.

`Trace.load` materializes every event, and a recording session keeps its
events in memory too — a *documented* v0.5 ceiling (see README Known
limitations; indexed/lazy load is roadmapped). These tests pin the practical
envelope so the ceiling is measured, not guessed, and so a regression that
makes load/replay super-linear shows up as a CI timeout instead of a user
report. Bounds are deliberately generous (slow CI runners); locally this
whole file runs in a couple of seconds.
"""

from __future__ import annotations

import json
import time

import rewind
from rewind.trace import Event, Trace, write_event


def _write_synthetic_trace(path, n_events: int, payload_chars: int) -> None:
    """Write a trace the way the recorder does (header + event lines), with
    fingerprints matching what replay will compute for the same calls."""
    from rewind.trace import fingerprint, to_jsonable

    trace = Trace()
    with open(path, "w", encoding="utf-8") as f:
        trace.write_header(f)
        blob = "x" * payload_chars
        for i in range(n_events):
            request = to_jsonable({"args": [], "kwargs": {"prompt": f"step-{i}", "ctx": blob}})
            ev = Event(
                seq=i, kind="llm", name="agent.llm",
                fingerprint=fingerprint("llm", "agent.llm", request),
                request=request,
                response={
                    "model": "gpt-4o",
                    "text": f"answer-{i}: " + blob,
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                },
            )
            write_event(f, ev)


def test_5k_event_trace_loads_replays_and_accounts_within_bounds(tmp_path):
    n = 5_000
    path = tmp_path / "big.rewind"
    _write_synthetic_trace(path, n, payload_chars=2_000)  # ~10 chars shy of 4KB/event
    size_mb = path.stat().st_size / 1e6
    assert 15 < size_mb < 60, f"unexpected synthetic trace size: {size_mb:.1f} MB"

    t0 = time.perf_counter()
    trace = Trace.load(path)
    load_s = time.perf_counter() - t0
    assert len(trace) == n
    assert load_s < 15, f"Trace.load took {load_s:.1f}s for {size_mb:.0f} MB"

    # Full strict positional replay of all 5k events.
    @rewind.llm(name="agent.llm")
    def call(prompt, ctx):
        raise AssertionError("must be served from the trace")

    blob = "x" * 2_000
    t0 = time.perf_counter()
    with rewind.replay(path, require_full_consumption=True):
        for i in range(n):
            out = call(prompt=f"step-{i}", ctx=blob)
            assert out["text"].startswith(f"answer-{i}")
    replay_s = time.perf_counter() - t0
    assert replay_s < 30, f"strict replay of {n} events took {replay_s:.1f}s"

    # Accounting sweeps every event once.
    acct = rewind.account(trace)
    assert acct.total_input_tokens == n * 100
    assert acct.total_output_tokens == n * 50

    print(
        f"\nscale: {n} events, {size_mb:.1f} MB on disk; "
        f"load {load_s:.2f}s, strict replay {replay_s:.2f}s"
    )


def test_torn_tail_on_large_trace_still_loads(tmp_path):
    """Crash-safety must not degrade with size: a big trace whose final line
    was torn mid-write loads everything before it."""
    import warnings

    n = 2_000
    path = tmp_path / "torn.rewind"
    _write_synthetic_trace(path, n, payload_chars=500)
    whole = path.read_text()
    path.write_text(whole[: len(whole) - 137])  # tear the last event line

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = Trace.load(path)
    assert len(trace) == n - 1
    assert json.loads(json.dumps(trace.events[-1].to_dict()))  # intact tail event
