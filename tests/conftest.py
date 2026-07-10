"""Shared test harness: a tiny but real tool-using agent.

The agent's protocol: the LLM returns either "TOOL:<query>" (call the
search tool, then ask again with the result appended) or "FINAL:<answer>"
(stop). Driven by a swappable backend so tests can inject ScriptedLLM
for recording, NeverCalled for replay-offline proofs, or a fresh script
for fork suffixes. This is the miniature of every real agent loop.
"""

from __future__ import annotations

from typing import Any

import pytest

import rewind


class Backend:
    """Mutable holder so tests can swap the live LLM under the same agent."""

    def __init__(self, impl: Any) -> None:
        self.impl = impl

    def complete(self, **request: Any) -> Any:
        return self.impl.complete(**request)


def make_agent(backend: Backend):
    """Build an agent whose LLM and tool calls are rewind-intercepted."""

    @rewind.llm(name="agent.llm")
    def call_llm(**request: Any) -> Any:
        return backend.complete(**request)

    @rewind.tool(name="agent.search")
    def search(query: str) -> dict[str, Any]:
        # Deterministic fake tool; in real life this hits a search API.
        return {"results": [f"result for {query!r}"]}

    def run(task: str) -> dict[str, Any]:
        transcript: list[Any] = []
        response = call_llm(prompt=task)
        transcript.append(response)
        steps = 0
        while isinstance(response, str) and response.startswith("TOOL:"):
            steps += 1
            if steps > 20:  # safety valve for generated scripts
                raise RuntimeError("agent loop exceeded 20 steps")
            query = response[len("TOOL:"):]
            tool_result = search(query)
            transcript.append(tool_result)
            response = call_llm(prompt=f"{task} | evidence: {tool_result['results'][0]}")
            transcript.append(response)
        return {"final": response, "transcript": transcript}

    return run


@pytest.fixture
def trace_path(tmp_path):
    return tmp_path / "run.rewind"


def shadow_module(monkeypatch, name: str, mod: Any) -> None:
    """Install a fake module in sys.modules, PURGING any cached real module
    and all its submodules for the test's duration (monkeypatch restores
    them on teardown).

    Shadowing only the top-level key is not hermetic: if any earlier test
    imported the real SDK (directly, or transitively via a framework
    importorskip), deep imports like `from openai.types.chat import ...`
    resolve against the cached REAL submodule instead of the fake tree --
    making every fake-SDK test order-dependent. The purge makes the fake
    win regardless of what ran before."""
    import sys

    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        monkeypatch.delitem(sys.modules, key)
    monkeypatch.setitem(sys.modules, name, mod)
