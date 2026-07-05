"""match='parallel': identity-based replay for concurrent tool calls."""

from __future__ import annotations

import asyncio

import pytest

import rewind
from rewind.errors import DivergenceError


@rewind.tool(name="fetch")
def fetch(url: str) -> dict:
    return {"body": f"contents of {url}"}


@rewind.tool(name="fetch_async")
async def fetch_async(url: str) -> dict:
    await asyncio.sleep(0)
    return {"body": f"contents of {url}"}


def test_reordered_calls_replay_by_identity(trace_path):
    with rewind.record(trace_path):
        a = fetch(url="https://a.example")
        b = fetch(url="https://b.example")

    # Completion order flips on replay -- exactly what concurrency does.
    with rewind.replay(trace_path, match="parallel"):
        b2 = fetch(url="https://b.example")
        a2 = fetch(url="https://a.example")
    assert (a2, b2) == (a, b)


def test_strict_rejects_the_same_reordering(trace_path):
    with rewind.record(trace_path):
        fetch(url="https://a.example")
        fetch(url="https://b.example")

    with pytest.raises(DivergenceError):
        with rewind.replay(trace_path, match="strict"):
            fetch(url="https://b.example")


def test_gather_replays_in_any_completion_order(trace_path):
    """A genuinely concurrent agent: record with gather, replay with gather."""

    async def run():
        return await asyncio.gather(
            fetch_async(url="https://a.example"),
            fetch_async(url="https://b.example"),
            fetch_async(url="https://c.example"),
        )

    with rewind.record(trace_path):
        live = asyncio.run(run())

    async def run_scrambled():
        # Reverse issue order to simulate a different completion order.
        c = await fetch_async(url="https://c.example")
        a = await fetch_async(url="https://a.example")
        b = await fetch_async(url="https://b.example")
        return [a, b, c]

    with rewind.replay(trace_path, match="parallel"):
        replayed = asyncio.run(run_scrambled())
    assert replayed == live


def test_duplicate_identical_requests_served_fifo(trace_path):
    """Two byte-identical requests consume their events in recorded order."""
    responses = iter([{"n": 1}, {"n": 2}])

    @rewind.tool(name="dup")
    def dup(x: int) -> dict:
        return next(responses)

    with rewind.record(trace_path):
        first = dup(x=7)
        second = dup(x=7)
    assert (first, second) == ({"n": 1}, {"n": 2})

    with rewind.replay(trace_path, match="parallel"):
        assert dup(x=7) == {"n": 1}, "first identical call gets the earlier event"
        assert dup(x=7) == {"n": 2}


def test_unknown_request_is_divergence(trace_path):
    with rewind.record(trace_path):
        fetch(url="https://a.example")

    with pytest.raises(DivergenceError, match="identity"):
        with rewind.replay(trace_path, match="parallel"):
            fetch(url="https://EVIL.example")


def test_unconsumed_warning_counts_served_events(trace_path):
    with rewind.record(trace_path):
        fetch(url="https://a.example")
        fetch(url="https://b.example")

    # Consume only the LATER event: cursor jumps to the end, but the
    # warning must still fire because one event was never served.
    with pytest.warns(rewind.UnconsumedEventsWarning):
        with rewind.replay(trace_path, match="parallel"):
            fetch(url="https://b.example")
