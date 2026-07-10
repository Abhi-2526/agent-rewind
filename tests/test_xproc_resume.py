"""Cross-process resume: the human-in-the-loop workflow, stdlib-only.

The shape rewind's README sells: an agent runs (or crashes) in process A;
later — a different interpreter, different hash seed, maybe a different day —
process B replays the trace, or forks past the end to CONTINUE the run with
fresh live calls; process C replays the extended trace end-to-end. Everything
here rides the crash-safe file format + cross-process fingerprint stability;
no SDKs involved, so this runs everywhere.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

# One driver script, three modes. Written to a temp file and run in fresh
# interpreters with DIFFERENT PYTHONHASHSEEDs, because hash randomization is a
# per-process startup choice that in-process tests cannot vary.
_DRIVER = textwrap.dedent(
    """
    import sys
    import rewind

    mode, path = sys.argv[1], sys.argv[2]

    @rewind.llm(name="agent.llm")
    def call_llm(prompt, tags):
        # `tags` is a SET: its serialization order is hash-dependent, which is
        # exactly what must NOT leak into the fingerprint across processes.
        assert mode in ("record", "extend"), "live call during replay!"
        return f"answer:{prompt}"

    @rewind.tool(name="agent.search")
    def search(query):
        assert mode in ("record", "extend"), "live call during replay!"
        return {"results": [f"hit:{query}"]}

    def first_half():
        a = call_llm("plan the trip", tags={"travel", "planning", "urgent"})
        b = search("flights to SFO")
        return a, b

    def second_half():
        return call_llm("book the best option", tags={"travel", "booking"})

    if mode == "record":
        with rewind.record(path):
            first_half()
        print("record OK")
    elif mode == "replay":
        with rewind.replay(path, require_full_consumption=True):
            first_half()
        print("replay OK")
    elif mode == "extend":
        n = len(rewind.Trace.load(path))
        with rewind.fork(path, at=n, save_as=sys.argv[3]) as session:
            first_half()          # served from history
            out = second_half()   # live continuation
        assert out == "answer:book the best option"
        assert len(session.new_events) == 1
        print("extend OK")
    elif mode == "replay-full":
        with rewind.replay(path, require_full_consumption=True):
            first_half()
            second_half()
        print("replay-full OK")
    """
)


def _run(driver: Path, mode: str, args: list[str], seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    proc = subprocess.run(
        [sys.executable, str(driver), mode, *args],
        capture_output=True, text=True, timeout=120, env=env,
        cwd=str(driver.parent),
    )
    assert proc.returncode == 0, (
        f"{mode} (seed {seed}) failed:\n{proc.stdout}\n{proc.stderr}"
    )
    return proc.stdout


def test_record_replay_resume_across_processes(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    base = tmp_path / "run.rewind"
    extended = tmp_path / "extended.rewind"

    # Process A records; B strictly replays under a different hash seed; C
    # forks past the end and continues live; D replays the extended trace.
    assert "record OK" in _run(driver, "record", [str(base)], seed="1")
    assert "replay OK" in _run(driver, "replay", [str(base)], seed="42")
    assert "extend OK" in _run(driver, "extend", [str(base), str(extended)], seed="7")
    assert "replay-full OK" in _run(driver, "replay-full", [str(extended)], seed="99")

    # The extended trace carries provenance back to the base recording.
    import rewind

    trace = rewind.Trace.load(extended)
    assert trace.meta["forked_from"]["path"] == str(base)
    assert trace.meta["forked_from"]["at"] == 2
    assert len(trace) == 3
