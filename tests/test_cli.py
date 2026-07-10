"""CLI behavior: clean errors for bad inputs, aligned output columns."""

from __future__ import annotations

import pytest

import rewind
from rewind.cli import main


@pytest.fixture
def mixed_trace(trace_path):
    """A trace containing all three event kinds, for output-format tests."""

    @rewind.llm(name="ask")
    def ask(prompt: str) -> str:
        return f"answer to {prompt}"

    @rewind.tool(name="fetch")
    def fetch(url: str) -> str:
        return f"body of {url}"

    @rewind.memory(name="recall")
    def recall(key: str) -> str:
        return f"memory for {key}"

    with rewind.record(trace_path):
        ask("q")
        fetch("http://x")
        recall("k")
    return trace_path


def test_show_missing_file_is_a_clean_error(capsys):
    """The most common CLI mistake must not produce a Python traceback."""
    rc = main(["show", "does-not-exist.rewind"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "trace file not found" in captured.err
    assert "Traceback" not in captured.err


def test_diff_missing_file_is_a_clean_error(tmp_path, capsys):
    rc = main(["diff", str(tmp_path / "a.rewind"), str(tmp_path / "b.rewind")])
    assert rc == 2
    captured = capsys.readouterr()
    assert "trace file not found" in captured.err


def test_corrupt_trace_is_a_clean_error(tmp_path, capsys):
    bad = tmp_path / "bad.rewind"
    bad.write_text("this is not a rewind trace\n")
    rc = main(["show", str(bad)])
    assert rc == 2
    captured = capsys.readouterr()
    assert "invalid header" in captured.err


def test_show_aligns_name_column_across_kinds(mixed_trace, capsys):
    """'memory' is longer than 'llm'/'tool'; the name column must not shift."""
    assert main(["show", str(mixed_trace)]) == 0
    lines = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("[")
    ]
    assert len(lines) == 3
    name_columns = {
        line.index(name) for line, name in zip(lines, ["ask", "fetch", "recall"])
    }
    assert len(name_columns) == 1, f"name column drifts across kinds: {lines}"


def _weird_trace(tmp_path, **evfields):
    import json
    from rewind.trace import FORMAT_VERSION
    hdr = json.dumps({"rewind_format": FORMAT_VERSION, "created_at": 0.0, "meta": {}})
    ev = {"seq": 0, "kind": "llm", "name": "m", "fingerprint": "f",
          "request": {}, "response": {}, "ts": 0.0, "duration_ms": 1.0}
    ev.update(evfields)
    p = tmp_path / "weird.rewind"
    p.write_text(hdr + "\n" + json.dumps(ev) + "\n")
    return str(p)


def test_cli_show_tolerates_non_numeric_ts_and_duration(tmp_path, capsys):
    """Display-only fields (ts, duration_ms) don't affect replay; a foreign
    trace with weird ones must render, not crash the viewer."""
    p = _weird_trace(tmp_path, ts="not-a-time", duration_ms="slow")
    rc = main(["show", p])
    out = capsys.readouterr()
    assert "Traceback" not in (out.out + out.err)
    assert rc == 0


def test_cli_stats_tolerates_non_numeric_duration(tmp_path, capsys):
    p = _weird_trace(tmp_path, duration_ms="slow")
    rc = main(["stats", p])
    out = capsys.readouterr()
    assert "Traceback" not in (out.out + out.err)
    assert rc == 0
