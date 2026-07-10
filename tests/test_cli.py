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


# -- stats price plumbing + diff exit codes + stepper fallback -----------------


def _usage_trace(trace_path, model="gpt-4o"):
    @rewind.llm(name="ask")
    def ask(**kw):
        return {"model": model,
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}

    with rewind.record(trace_path):
        ask(model=model)
    return trace_path


def test_stats_price_override_changes_cost(trace_path, capsys):
    _usage_trace(trace_path)
    assert main(["stats", str(trace_path), "--price", "gpt-4o=100/1"]) == 0
    out = capsys.readouterr().out
    assert "$100.00" in out


def test_stats_malformed_price_is_exit_2(trace_path, capsys):
    _usage_trace(trace_path)
    for bad in ("gpt-4o", "gpt-4o=10", "gpt-4o=a/b", "gpt-4o=-1/5"):
        assert main(["stats", str(trace_path), "--price", bad]) == 2
        assert "error" in capsys.readouterr().err


def test_stats_prices_file_paths(trace_path, tmp_path, capsys):
    _usage_trace(trace_path)
    good = tmp_path / "prices.json"
    good.write_text('{"gpt-4o": [50, 1]}')
    assert main(["stats", str(trace_path), "--prices-file", str(good)]) == 0
    assert "$50.00" in capsys.readouterr().out

    # object form
    good.write_text('{"gpt-4o": {"input": 25, "output": 1}}')
    assert main(["stats", str(trace_path), "--prices-file", str(good)]) == 0
    assert "$25.00" in capsys.readouterr().out

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json")
    assert main(["stats", str(trace_path), "--prices-file", str(bad_json)]) == 2
    capsys.readouterr()

    not_object = tmp_path / "arr.json"
    not_object.write_text("[1, 2]")
    assert main(["stats", str(trace_path), "--prices-file", str(not_object)]) == 2
    capsys.readouterr()

    bad_entry = tmp_path / "entry.json"
    bad_entry.write_text('{"gpt-4o": [1]}')
    assert main(["stats", str(trace_path), "--prices-file", str(bad_entry)]) == 2
    assert main(["stats", str(trace_path), "--prices-file",
                 str(tmp_path / "missing.json")]) == 2
    capsys.readouterr()


def test_diff_exit_codes_are_a_ci_gate(mixed_trace, trace_path, tmp_path, capsys):
    same = main(["diff", str(mixed_trace), str(mixed_trace)])
    assert same == 0

    @rewind.llm(name="ask")
    def ask(prompt):
        return "a DIFFERENT answer"

    other = tmp_path / "other.rewind"
    with rewind.record(other):
        ask("q")
    assert main(["diff", str(mixed_trace), str(other)]) == 1
    out = capsys.readouterr().out
    assert "first divergence" in out


def test_show_verbose_renders_error_events(trace_path, capsys):
    @rewind.tool(name="boom")
    def boom():
        raise ValueError("kaput")

    with pytest.raises(ValueError):
        with rewind.record(trace_path):
            boom()
    assert main(["show", str(trace_path), "-v"]) == 0
    out = capsys.readouterr().out
    assert "ERR ValueError" in out
    assert "kaput" in out


def test_show_interactive_no_tui_uses_line_stepper(mixed_trace, capsys, monkeypatch):
    """-i with --no-tui must use the stdin line stepper even where a TUI could
    run; 'q' quits cleanly."""
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("n\nq\n"))
    assert main(["show", str(mixed_trace), "-i", "--no-tui"]) == 0
    out = capsys.readouterr().out
    assert "commands:" in out  # the line stepper banner, not curses
