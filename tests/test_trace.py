"""Trace format: round-trips, versioning, redaction, crash tolerance."""

from __future__ import annotations

import json

import pytest

import rewind
from rewind.trace import Event, Trace, to_jsonable


def _sample_trace() -> Trace:
    t = Trace(meta={"task": "unit"})
    t.events.append(
        Event(seq=0, kind="llm", name="m", fingerprint="f0",
              request={"prompt": "hi"}, response="hello", duration_ms=1.5)
    )
    t.events.append(
        Event(seq=1, kind="tool", name="s", fingerprint="f1",
              request={"args": ["q"], "kwargs": {}},
              error={"type": "ValueError", "message": "boom"}, duration_ms=0.2)
    )
    return t


def test_dump_load_round_trip(tmp_path):
    t = _sample_trace()
    p = tmp_path / "t.rewind"
    t.dump(p)
    loaded = Trace.load(p)
    assert loaded.version == t.version
    assert loaded.meta == t.meta
    assert [e.to_dict() for e in loaded] == [
        e.to_dict() for e in t
    ], "round-trip must be lossless"


def test_load_rejects_future_version(tmp_path):
    p = tmp_path / "future.rewind"
    p.write_text(json.dumps({"rewind_format": 999, "created_at": 0, "meta": {}}) + "\n")
    with pytest.raises(rewind.TraceFormatError, match="newer"):
        Trace.load(p)


def test_load_rejects_non_trace_file(tmp_path):
    p = tmp_path / "not_a_trace.txt"
    p.write_text("hello world\n")
    with pytest.raises(rewind.TraceFormatError):
        Trace.load(p)


def test_load_rejects_missing_file(tmp_path):
    with pytest.raises(rewind.TraceFormatError, match="not found"):
        Trace.load(tmp_path / "nope.rewind")


def test_truncated_final_line_is_tolerated(tmp_path):
    """Recorder crashed mid-write: everything before the partial line survives."""
    t = _sample_trace()
    p = tmp_path / "t.rewind"
    t.dump(p)
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"seq": 2, "kind": "llm", "na')  # no newline: torn write
    with pytest.warns(UserWarning, match="truncated"):
        loaded = Trace.load(p)
    assert len(loaded) == 2


def test_corrupt_middle_line_is_an_error(tmp_path):
    """Corruption that is NOT a torn tail must fail loudly, not silently skip."""
    t = _sample_trace()
    p = tmp_path / "t.rewind"
    t.dump(p)
    lines = p.read_text().splitlines(keepends=True)
    lines[1] = "!!not json!!\n"
    p.write_text("".join(lines))
    with pytest.raises(rewind.TraceFormatError, match="corrupt"):
        Trace.load(p)


def test_to_jsonable_warns_on_lossy_values():
    class Opaque:
        def __repr__(self) -> str:
            return "<Opaque>"

    with pytest.warns(rewind.LossySerializationWarning):
        out = to_jsonable({"x": Opaque()})
    assert out == {"x": {"__repr__": "<Opaque>"}}


def test_to_jsonable_handles_dataclasses_and_bytes():
    import dataclasses

    @dataclasses.dataclass
    class Point:
        x: int
        y: int

    assert to_jsonable(Point(1, 2)) == {"x": 1, "y": 2}
    assert to_jsonable(b"hi") == {"__bytes_utf8__": "hi"}


def test_redaction_never_reaches_disk(tmp_path):
    """Secrets must not appear anywhere in the trace file."""

    def redact(value):
        def scrub(v):
            if isinstance(v, str):
                return v.replace("sk-SECRET", "[REDACTED]")
            if isinstance(v, dict):
                return {k: scrub(x) for k, x in v.items()}
            if isinstance(v, list):
                return [scrub(x) for x in v]
            return v

        return scrub(value)

    @rewind.llm
    def call(**req):
        return f"echo {req['key']}"

    p = tmp_path / "t.rewind"
    with rewind.record(p, redact=redact):
        call(key="sk-SECRET")

    raw = p.read_text()
    assert "sk-SECRET" not in raw
    assert "[REDACTED]" in raw
