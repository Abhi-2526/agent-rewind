"""Raw stdlib `concurrent.futures.ThreadPoolExecutor` starts each worker with an
EMPTY contextvars context, so a decorated/patched call in a worker thread finds
no session: rewind neither records nor replays it, and warns via
ThreadlessCallWarning.

`patch_thread_pool()` copies the submitting thread's context into workers so
those calls ARE captured. Thread completion order is nondeterministic, so such
runs replay order-independently with match="parallel".

(Well-behaved frameworks that fan out over a thread pool copy the context
themselves -- LangChain uses its own `ContextThreadPoolExecutor` -- so they
record fine WITHOUT this patch; the gap is genuinely raw stdlib threads.)
"""

from __future__ import annotations

import concurrent.futures as cf

import pytest

import rewind
from rewind.mock import NeverCalled
from rewind.session import ThreadlessCallWarning


class EchoBackend:
    """Deterministic per-prompt answer, so concurrent calls are race-free."""

    def complete(self, **request):
        return f"answer:{request['prompt']}"


def _agent(backend):
    @rewind.llm(name="agent.llm")
    def call_llm(**request):
        return backend.complete(**request)

    return call_llm


def _fan_out(call_llm, prompts):
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        return sorted(ex.map(lambda p: call_llm(prompt=p), prompts))


def test_threadpool_calls_unrecorded_without_patch(trace_path):
    """Baseline: the gap. Worker-thread calls aren't recorded, and rewind warns."""
    call = _agent(EchoBackend())
    with pytest.warns(ThreadlessCallWarning):
        with rewind.record(trace_path):
            _fan_out(call, ["a", "b", "c", "d"])
    assert len(rewind.Trace.load(trace_path).events) == 0


def test_patch_thread_pool_records_and_replays_offline(trace_path):
    """The fix: propagate context -> worker-thread calls are recorded and replay
    offline under the parallel (identity) matcher."""
    call = _agent(EchoBackend())
    unpatch = rewind.patch_thread_pool()
    try:
        with rewind.record(trace_path):
            rec = _fan_out(call, ["a", "b", "c", "d"])
        assert len(rewind.Trace.load(trace_path).events) == 4

        call_offline = _agent(NeverCalled())  # any live call would explode
        with rewind.replay(trace_path, match="parallel"):
            rep = _fan_out(call_offline, ["a", "b", "c", "d"])
        assert rep == rec == ["answer:a", "answer:b", "answer:c", "answer:d"]
    finally:
        unpatch()


def test_patch_thread_pool_covers_executor_map_and_submit(trace_path):
    """Both `.submit()` and `.map()` propagate context (map is built on submit)."""
    call = _agent(EchoBackend())
    unpatch = rewind.patch_thread_pool()
    try:
        with rewind.record(trace_path):
            with cf.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(call, prompt=p) for p in ("x", "y")]
                got = sorted(f.result() for f in futs)
        assert got == ["answer:x", "answer:y"]
        assert len(rewind.Trace.load(trace_path).events) == 2
    finally:
        unpatch()


def test_patch_thread_pool_unpatch_restores_original(trace_path):
    """After unpatch, the executor is back to the stdlib behaviour (gap returns)."""
    import concurrent.futures as _cf

    before = _cf.ThreadPoolExecutor.submit
    unpatch = rewind.patch_thread_pool()
    assert _cf.ThreadPoolExecutor.submit is not before
    unpatch()
    assert _cf.ThreadPoolExecutor.submit is before
