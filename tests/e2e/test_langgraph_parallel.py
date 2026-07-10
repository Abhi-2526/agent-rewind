"""LangGraph PARALLEL branches under rewind — the fan-out shape the sequential
langgraph scenario doesn't exercise.

Two branch nodes run in the same superstep (LangGraph executes them
concurrently on its context-copying executor), each making its own ChatOpenAI
call; a join node makes a third. Branch completion order is nondeterministic,
so the trace is recorded in whatever order the calls landed and must replay
offline with `match="parallel"` (identity-based), consuming every event.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

import pytest

import rewind

pytest.importorskip("langgraph")
pytest.importorskip("langchain_openai")
httpx = pytest.importorskip("httpx")


def _chat_body(text: str) -> dict:
    return {
        "id": f"chatcmpl-{abs(hash(text)) % 10_000}",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": text},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_langgraph_parallel_branches_replay_with_parallel_matcher(tmp_path):
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        import json as _json

        prompt = _json.loads(request.content)["messages"][-1]["content"]
        # Deterministic per-branch answers keyed off the prompt.
        if "climate" in prompt:
            return httpx.Response(200, json=_chat_body("branch-a: warm"))
        if "economy" in prompt:
            return httpx.Response(200, json=_chat_body("branch-b: growing"))
        return httpx.Response(200, json=_chat_body("joined summary"))

    def make_llm():
        return ChatOpenAI(
            model="gpt-4o", api_key="sk-test", base_url="https://mock.test/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            max_retries=0,
        )

    class State(TypedDict):
        findings: Annotated[list[str], operator.add]

    llm = make_llm()

    def branch_a(state: State) -> State:
        return {"findings": [llm.invoke("report on the climate").content]}

    def branch_b(state: State) -> State:
        return {"findings": [llm.invoke("report on the economy").content]}

    def join(state: State) -> State:
        summary = llm.invoke("summarize: " + " | ".join(sorted(state["findings"])))
        return {"findings": [summary.content]}

    g = StateGraph(State)
    g.add_node("branch_a", branch_a)
    g.add_node("branch_b", branch_b)
    g.add_node("join", join)
    g.add_edge(START, "branch_a")
    g.add_edge(START, "branch_b")  # same superstep as branch_a: parallel fan-out
    g.add_edge("branch_a", "join")
    g.add_edge("branch_b", "join")
    g.add_edge("join", END)
    app = g.compile()

    unpatch = rewind.patch_openai()
    try:
        path = tmp_path / "lg_parallel.rewind"
        with rewind.record(path):
            recorded = app.invoke({"findings": []})
        assert "joined summary" in recorded["findings"][-1]

        trace = rewind.Trace.load(path)
        assert len(trace) == 3  # two parallel branch calls + the join call
        assert [e.seq for e in trace.events] == [0, 1, 2]  # contiguous seqs

        # Offline replay: branch order may differ from the recording — serve
        # by identity, and require every recorded event to be consumed.
        poison["on"] = True
        with rewind.replay(path, match="parallel", require_full_consumption=True):
            replayed = app.invoke({"findings": []})
        assert "joined summary" in replayed["findings"][-1]
        assert sorted(replayed["findings"][:2]) == sorted(recorded["findings"][:2])
    finally:
        unpatch()
