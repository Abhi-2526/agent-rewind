"""Test doubles.

ScriptedLLM is both our own test backbone AND a user-facing feature:
anyone building an agent can script model behavior deterministically
without an API key. It is intentionally in the public API.
"""

from __future__ import annotations

from typing import Any, Sequence

from .errors import LiveCallDuringReplay, ScriptExhausted

ScriptItem = Any  # a response value, an Exception to raise, or a callable(request)->response


class ScriptedLLM:
    """A fake LLM backend that plays a predefined script of responses.

        llm = ScriptedLLM(["TOOL:search cats", "FINAL: cats are great"])
        llm.complete(prompt="...")  # -> "TOOL:search cats"
        llm.complete(prompt="...")  # -> "FINAL: cats are great"

    Script items may be:
      * a plain value  -> returned as the response
      * an Exception   -> raised (simulate provider failures)
      * a callable     -> called with the request kwargs, result returned
    """

    def __init__(self, script: Sequence[ScriptItem]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self._index = 0

    @property
    def remaining(self) -> int:
        return len(self.script) - self._index

    def complete(self, **request: Any) -> Any:
        self.calls.append(request)
        if self._index >= len(self.script):
            raise ScriptExhausted(
                f"ScriptedLLM exhausted after {len(self.script)} responses; "
                f"unexpected call: {request!r}"
            )
        item = self.script[self._index]
        self._index += 1
        if isinstance(item, type) and issubclass(item, Exception):
            raise item()  # a scripted exception CLASS -> instantiate and raise
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(**request)  # "called with the request kwargs" (docstring)
        return item


class NeverCalled:
    """A backend that fails the test if any live call reaches it.

    Use as the 'live' backend during replay to PROVE the replay was fully
    offline -- if the agent escapes the trace, this screams immediately.
    """

    def __init__(self, label: str = "live backend") -> None:
        self.label = label

    def complete(self, **request: Any) -> Any:
        raise LiveCallDuringReplay(
            f"{self.label} was called during replay -- replay is supposed to be "
            f"fully offline. Request: {request!r}"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise LiveCallDuringReplay(
            f"{self.label} was called during replay. args={args!r} kwargs={kwargs!r}"
        )
