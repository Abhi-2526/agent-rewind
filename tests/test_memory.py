"""kind="memory": external state reads as first-class recorded events."""

from __future__ import annotations

import pytest

import rewind


def test_memory_records_and_replays(trace_path):
    store = {"paris": "capital of france", "tokyo": "capital of japan"}

    @rewind.memory(name="kv.get")
    def recall(key: str) -> str:
        return store[key]

    @rewind.memory
    def vector_search(query: str) -> str:  # bare decorator form
        return store["tokyo"]

    with rewind.record(trace_path):
        assert recall("paris") == "capital of france"
        assert vector_search("japan") == "capital of japan"

    tr = rewind.Trace.load(trace_path)
    assert [e.kind for e in tr.events] == ["memory", "memory"]
    assert tr.events[0].name == "kv.get"

    store.clear()  # the live store is gone; replay must not notice
    with rewind.replay(trace_path):
        assert recall("paris") == "capital of france"
        assert vector_search("japan") == "capital of japan"


def test_memory_divergence_names_the_kind(trace_path):
    @rewind.memory(name="kv.get")
    def recall(key: str) -> str:
        return "v"

    @rewind.tool(name="kv.get")
    def recall_as_tool(key: str) -> str:
        raise AssertionError("must not go live")

    with rewind.record(trace_path):
        recall("k")
    # Same name, same payload, wrong kind: memory events are not tools.
    with pytest.raises(rewind.DivergenceError):
        with rewind.replay(trace_path):
            recall_as_tool("k")


def test_stats_counts_memory(trace_path, capsys):
    from rewind.cli import main

    @rewind.memory(name="kv.get")
    def recall(key: str) -> str:
        return "v"

    with rewind.record(trace_path):
        recall("k")
    assert main(["stats", str(trace_path)]) == 0
    assert "memory=1" in capsys.readouterr().out
