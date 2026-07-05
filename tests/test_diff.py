"""Trace diffing: locating and describing divergence between two runs."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

import rewind
from rewind.diff import diff_traces, render_text

from conftest import Backend, make_agent


def _run(path, script, prompt="task"):
    backend = Backend(rewind.ScriptedLLM(script))
    agent = make_agent(backend)
    with rewind.record(path):
        agent(prompt)
    return path


def test_identical_runs_do_not_diverge(tmp_path):
    script = ["TOOL:alpha", "FINAL:done"]
    a = _run(tmp_path / "a.rewind", list(script))
    b = _run(tmp_path / "b.rewind", list(script))
    diff = diff_traces(a, b)
    assert not diff.diverged
    assert diff.first_divergence is None
    assert diff.summary()["equal"] == len(diff.entries) > 0
    assert "identical" in render_text(diff)


def test_changed_response_is_first_divergence(tmp_path):
    """Same question, different answer at the last llm step."""
    a = _run(tmp_path / "a.rewind", ["TOOL:alpha", "FINAL:done"])
    b = _run(tmp_path / "b.rewind", ["TOOL:alpha", "FINAL:different"])
    diff = diff_traces(a, b)
    assert diff.diverged
    fd = diff.first_divergence
    assert fd is not None
    # events: 0 llm, 1 tool, 2 llm(final) -- only the final answer changed
    assert fd.step == 2
    assert fd.op == "changed"
    assert fd.similarity is not None and 0.0 <= fd.similarity <= 1.0
    # the two entries before it are equal context
    assert [e.op for e in diff.entries[:2]] == ["equal", "equal"]


def test_extra_tool_round_is_insertion(tmp_path):
    a = _run(tmp_path / "a.rewind", ["TOOL:alpha", "FINAL:done"])
    b = _run(tmp_path / "b.rewind", ["TOOL:alpha", "TOOL:beta", "FINAL:done"])
    diff = diff_traces(a, b)
    s = diff.summary()
    assert diff.diverged
    assert s["inserted"] >= 1
    assert s["deleted"] == 0


def test_dropped_tool_round_is_deletion(tmp_path):
    a = _run(tmp_path / "a.rewind", ["TOOL:alpha", "TOOL:beta", "FINAL:done"])
    b = _run(tmp_path / "b.rewind", ["TOOL:alpha", "FINAL:done"])
    diff = diff_traces(a, b)
    assert diff.summary()["deleted"] >= 1


def test_render_text_shows_marks_and_divergence(tmp_path):
    a = _run(tmp_path / "a.rewind", ["TOOL:alpha", "FINAL:done"])
    b = _run(tmp_path / "b.rewind", ["TOOL:alpha", "FINAL:different"])
    out = render_text(diff_traces(a, b))
    assert "first divergence at step 2" in out
    assert "~" in out  # changed mark
    assert "resp a:" in out and "resp b:" in out


def test_diff_accepts_paths_and_traces(tmp_path):
    a = _run(tmp_path / "a.rewind", ["FINAL:x"])
    b = _run(tmp_path / "b.rewind", ["FINAL:x"])
    from rewind import Trace

    d1 = diff_traces(a, b)
    d2 = diff_traces(Trace.load(a), Trace.load(b))
    assert [e.op for e in d1] == [e.op for e in d2]
    assert d1.a_path == str(a) and d2.a_path == "a"


def test_cli_diff_exit_codes(tmp_path, capsys):
    from rewind.cli import main

    script = ["TOOL:alpha", "FINAL:done"]
    a = str(_run(tmp_path / "a.rewind", list(script)))
    b = str(_run(tmp_path / "b.rewind", list(script)))
    c = str(_run(tmp_path / "c.rewind", ["TOOL:alpha", "FINAL:other"]))

    assert main(["diff", a, b]) == 0
    assert "identical" in capsys.readouterr().out
    assert main(["diff", a, c]) == 1  # CI-friendly: diverged
    assert "first divergence" in capsys.readouterr().out


def test_cli_show_includes_wall_clock_timestamps(tmp_path, capsys):
    import re

    from rewind.cli import main, render_step
    from rewind import Trace

    path = str(_run(tmp_path / "a.rewind", ["FINAL:done"]))
    assert main(["show", path]) == 0
    out = capsys.readouterr().out
    # HH:MM:SS.mmm wall-clock column on every event line
    assert re.search(r"\[\s*0\] \d{2}:\d{2}:\d{2}\.\d{3}  llm", out)
    # the interactive stepper's expanded view carries it too
    ev = Trace.load(path).events[0]
    assert re.search(r"\d{2}:\d{2}:\d{2}\.\d{3}", render_step(ev, 1))


# -- property: mutate step K, divergence detected at K ----------------------

_tool_word = st.sampled_from(["alpha", "beta", "gamma", "delta"])


@st.composite
def _scripts(draw):
    rounds = draw(st.lists(_tool_word, min_size=0, max_size=4))
    return [f"TOOL:{w}" for w in rounds] + ["FINAL:" + draw(_tool_word)]


@settings(max_examples=25, deadline=None)
@given(script=_scripts(), data=st.data())
def test_property_mutation_at_k_diverges_at_k(tmp_path_factory, script, data):
    """Corrupting one recorded response makes step K the first divergence."""
    tmp = tmp_path_factory.mktemp("diff")
    a = _run(tmp / "a.rewind", list(script))

    trace = rewind.Trace.load(a)
    k = data.draw(st.integers(min_value=0, max_value=len(trace.events) - 1))
    trace.events[k].response = "CORRUPTED:xyz"
    b = tmp / "b.rewind"
    trace.dump(b)

    diff = diff_traces(a, b)
    assert diff.diverged
    fd = diff.first_divergence
    assert fd is not None
    assert fd.step == k
