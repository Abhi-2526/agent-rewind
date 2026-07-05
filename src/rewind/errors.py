"""Exception hierarchy for rewind.

Design note: DivergenceError is not just an error -- it is the product.
When a replayed agent asks for something the trace cannot answer, that is
the debugging signal the user came for, so the error must carry enough
context (step, expected vs. actual, a readable diff) to be actionable
on its own.
"""

from __future__ import annotations

import difflib
import json
from typing import Any


class RewindError(Exception):
    """Base class for all rewind errors."""


class TraceFormatError(RewindError):
    """The trace file is malformed, truncated, or has an unsupported version."""


class ScriptExhausted(RewindError):
    """A ScriptedLLM ran out of scripted responses."""


class LiveCallDuringReplay(RewindError):
    """Raised by test doubles that must never be reached while replaying."""


class ReplayedError(RewindError):
    """Re-raised during replay in place of an exception that occurred at record time.

    We cannot reconstruct the original exception class safely (it may not be
    importable, or its constructor may have side effects), so we wrap it and
    preserve the original type name and message.
    """

    def __init__(self, original_type: str, message: str, step: int) -> None:
        self.original_type = original_type
        self.original_message = message
        self.step = step
        super().__init__(f"[replayed from step {step}] {original_type}: {message}")


class DivergenceError(RewindError):
    """Replay could not match the incoming call to the recorded trace.

    Carries structured fields so tools (CLI, pytest plugin) can render it,
    plus a human-readable unified diff in the message.
    """

    def __init__(
        self,
        step: int,
        reason: str,
        expected: dict[str, Any] | None = None,
        got: dict[str, Any] | None = None,
    ) -> None:
        self.step = step
        self.reason = reason
        self.expected = expected
        self.got = got
        super().__init__(self._render())

    def _render(self) -> str:
        lines = [f"Run diverged from trace at step {self.step}: {self.reason}"]
        if self.expected is not None and self.got is not None:
            exp = json.dumps(self.expected, indent=2, sort_keys=True, default=repr)
            act = json.dumps(self.got, indent=2, sort_keys=True, default=repr)
            diff = difflib.unified_diff(
                exp.splitlines(),
                act.splitlines(),
                fromfile="recorded",
                tofile="incoming",
                lineterm="",
            )
            lines.append("")
            lines.extend(diff)
        lines.append("")
        lines.append(
            "Hint: the agent code or prompt likely changed since this trace was "
            "recorded. Use match='ordered' to replay by position anyway, or "
            "re-record the trace."
        )
        return "\n".join(lines)
