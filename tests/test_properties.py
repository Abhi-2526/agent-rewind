"""Property-based tests: invariants over generated agent behaviors.

Instead of hand-picking scenarios, hypothesis generates random agent
behaviors (random tool-use sequences and final answers via ScriptedLLM),
and we assert the system's core contracts hold for ALL of them:

  P1. record(run) then replay -> identical outputs (round-trip determinism)
  P2. replaying twice -> identical outputs (idempotence)
  P3. fork at N -> the first N events replayed are byte-identical to the
      trace prefix, and no live call happens before N
  P4. the recorded trace structurally mirrors the script that produced it
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

import rewind
from rewind.mock import NeverCalled

from conftest import Backend, make_agent

# An agent behavior: 0..6 tool rounds, then a final answer.
tool_queries = st.lists(
    st.text(
        alphabet=st.characters(codec="utf-8", exclude_categories=("Cs",)),
        min_size=0,
        max_size=20,
    ),
    min_size=0,
    max_size=6,
)
final_answers = st.text(min_size=0, max_size=50)


def build_script(queries: list[str], final: str) -> list[str]:
    return [f"TOOL:{q}" for q in queries] + [f"FINAL:{final}"]


@given(queries=tool_queries, final=final_answers)
@settings(max_examples=60, deadline=None)
def test_p1_record_replay_round_trip(tmp_path_factory, queries, final):
    path = tmp_path_factory.mktemp("prop") / "run.rewind"
    backend = Backend(rewind.ScriptedLLM(build_script(queries, final)))
    agent = make_agent(backend)

    with rewind.record(path):
        recorded_result = agent("task")

    backend.impl = NeverCalled()  # prove offline
    with rewind.replay(path):
        replayed_result = agent("task")

    assert replayed_result == recorded_result


@given(queries=tool_queries, final=final_answers)
@settings(max_examples=30, deadline=None)
def test_p2_replay_idempotence(tmp_path_factory, queries, final):
    path = tmp_path_factory.mktemp("prop") / "run.rewind"
    backend = Backend(rewind.ScriptedLLM(build_script(queries, final)))
    agent = make_agent(backend)
    with rewind.record(path):
        agent("task")

    backend.impl = NeverCalled()
    results = []
    for _ in range(3):
        with rewind.replay(path):
            results.append(agent("task"))
    assert results[0] == results[1] == results[2]


@given(queries=st.lists(st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=4),
       final=final_answers, data=st.data())
@settings(max_examples=30, deadline=None)
def test_p3_fork_prefix_integrity(tmp_path_factory, queries, final, data):
    path = tmp_path_factory.mktemp("prop") / "run.rewind"
    backend = Backend(rewind.ScriptedLLM(build_script(queries, final)))
    agent = make_agent(backend)
    with rewind.record(path):
        agent("task")

    original = rewind.Trace.load(path)
    n_events = len(original)
    at = data.draw(st.integers(min_value=0, max_value=n_events), label="fork_at")

    # Live backend for the suffix: always answers FINAL immediately.
    live = rewind.ScriptedLLM([f"FINAL:fork-{i}" for i in range(20)])
    backend.impl = live
    forked_path = path.with_suffix(".forked")

    with rewind.fork(path, at=at, save_as=forked_path) as session:
        agent("task")

    forked = rewind.Trace.load(forked_path)
    # Prefix byte-identity: the first `at` events are the trace's, verbatim.
    for orig_ev, fork_ev in zip(original.events[:at], forked.events[:at]):
        assert orig_ev.to_dict() == fork_ev.to_dict()
    # No live call was made before the fork point.
    for ev in session.new_events:
        assert ev.seq >= at
        assert ev.live is True


@given(queries=tool_queries, final=final_answers)
@settings(max_examples=30, deadline=None)
def test_p4_trace_mirrors_behavior(tmp_path_factory, queries, final):
    path = tmp_path_factory.mktemp("prop") / "run.rewind"
    backend = Backend(rewind.ScriptedLLM(build_script(queries, final)))
    agent = make_agent(backend)
    with rewind.record(path):
        agent("task")

    trace = rewind.Trace.load(path)
    # Structure: (llm, tool) per tool round, plus the final llm call.
    expected_kinds = []
    for _ in queries:
        expected_kinds += ["llm", "tool"]
    expected_kinds += ["llm"]
    assert [e.kind for e in trace] == expected_kinds
    assert [e.seq for e in trace] == list(range(len(trace)))
    assert trace.events[-1].response == f"FINAL:{final}"
