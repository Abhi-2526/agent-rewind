"""Exception hierarchy for rewind.

Design note: DivergenceError is not just an error -- it is the product.
When a replayed agent asks for something the trace cannot answer, that is
the debugging signal the user came for, so the error must carry enough
context (step, expected vs. actual, a readable diff) to be actionable
on its own.
"""

from __future__ import annotations

import difflib
import importlib
import json
from typing import Any, cast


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

    Always raised as (at least) a ReplayedError so ``except ReplayedError``
    keeps working. When the original class can be resolved (see
    ``make_replayed_error``), the raised instance ALSO subclasses that class, so
    an agent's ``except ProviderError: retry()`` recovery path reproduces on
    replay -- otherwise the recovery would be silently skipped.
    """

    def __init__(self, original_type: str, message: str, step: int) -> None:
        self.original_type = original_type
        self.original_message = message
        self.step = step
        super().__init__(f"[replayed from step {step}] {original_type}: {message}")

    def __reduce__(self) -> "tuple[Any, tuple[Any, ...]]":
        # Without this, pickle/copy replay `Exception.__reduce__`, which calls
        # cls(*self.args) -- and `args` is the single rendered message, not the
        # three-argument signature above, so unpickling raises a confusing
        # TypeError. An agent fanning work over a ProcessPoolExecutor would see
        # that instead of the replay error it actually hit.
        #
        # Always reduces to plain ReplayedError, never the synthetic
        # `Replayed_<Base>` subclass make_replayed_error may have raised: those
        # classes are built at runtime and cannot be looked up by name in the
        # receiving process. Degrading to the base keeps `except ReplayedError`
        # (and the recorded type/message/step) intact across the boundary.
        return (ReplayedError, (self.original_type, self.original_message, self.step))


class _ReplayedResponseShim:
    """The slice of an HTTP response that error-recovery code commonly reads
    off a provider exception: ``e.response.status_code``, ``e.response.headers``
    (retry-after backoff logic), and the error body via ``.text`` / ``.json()``.

    Synthesized from the scalars ``Session._error_dict`` recorded; the live
    httpx response cannot be reconstructed offline. ``status_code`` falls back
    to 0 when the recording carried none. Anything beyond this surface raises
    an AttributeError that names rewind, so recovery code touching an exotic
    attribute fails with a diagnosis instead of a mystery."""

    def __init__(
        self, status_code: Any = None, headers: Any = None, body: Any = None
    ) -> None:
        self.status_code: int = status_code if isinstance(status_code, int) else 0
        self.headers: dict[str, str] = dict(headers) if isinstance(headers, dict) else {}
        self._body = body

    @property
    def text(self) -> str:
        if isinstance(self._body, str):
            return self._body
        if self._body is None:
            return ""
        return json.dumps(self._body, default=repr)

    def json(self) -> Any:
        if isinstance(self._body, str):
            return json.loads(self._body)  # may raise, like the real response
        return self._body

    def __repr__(self) -> str:
        return f"<ReplayedResponseShim status_code={self.status_code}>"

    def __getattr__(self, item: str) -> Any:
        raise AttributeError(
            f"replayed response shim has no attribute {item!r}. This error was "
            f"replayed by rewind from a recorded trace: only status_code, "
            f"headers, and the error body (.text / .json()) were recorded -- "
            f"the live HTTP response cannot be reconstructed offline."
        )


# Synthetic (original-class + ReplayedError) subclasses, cached per base class so
# repeated replays of the same error type don't rebuild the class each time.
_SYNTHETIC_CACHE: dict[type, type[ReplayedError]] = {}


def _resolve_exception_type(module: str, qualname: str) -> type | None:
    """Best-effort import of a recorded exception class from module + qualname.

    Returns None when it can't be resolved -- old traces that only stored
    {type, message}, a renamed/uninstalled class, or anything that isn't an
    exception class. Callers fall back to a plain ReplayedError.
    """
    if not module or not qualname:
        return None
    try:
        obj: Any = importlib.import_module(module)
    except Exception:
        return None
    for part in qualname.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    if isinstance(obj, type) and issubclass(obj, BaseException):
        return obj
    return None


def _synthetic_class(base: type) -> "type[ReplayedError] | None":
    """A subclass of both `base` and ReplayedError, or None if the pair can't be
    combined (metaclass/layout conflict). Overrides __str__ so the instance
    prints the original message regardless of a custom base __str__ that might
    read attributes we never reconstructed."""
    cached = _SYNTHETIC_CACHE.get(base)
    if cached is not None:
        return cached
    try:
        # The dynamic type() call returns plain `type` to the checker; the
        # bases make it a ReplayedError subclass by construction.
        cls = cast(
            "type[ReplayedError]",
            type(
                f"Replayed_{base.__name__}",
                (base, ReplayedError),
                {
                    "__rewind_replayed__": True,
                    "__str__": lambda self: self.original_message,
                    "__module__": ReplayedError.__module__,
                },
            ),
        )
    except Exception:
        return None
    _SYNTHETIC_CACHE[base] = cls
    return cls


def make_replayed_error(error: dict[str, Any], step: int) -> ReplayedError:
    """Build the exception to raise for a recorded error `error` at `step`.

    Returns a plain ReplayedError, or -- when the original class resolves -- an
    instance that is BOTH that class and a ReplayedError, with commonly-inspected
    scalar attributes (status_code, code, ...) reconstructed. The original class's
    __init__ is bypassed (it may need a live HTTP response or have side effects);
    attributes are set directly. Never raises; always returns something raiseable.
    """
    original_type = str(error.get("type", "Error"))
    message = str(error.get("message", ""))
    base = _resolve_exception_type(str(error.get("module", "")), str(error.get("qualname", "")))
    if base is not None and not issubclass(base, ReplayedError):
        cls = _synthetic_class(base)
        if cls is not None:
            try:
                exc = cls.__new__(cls)          # bypass both __init__s
                exc.args = (message,)
                exc.original_type = original_type
                exc.original_message = message
                exc.step = step
                attrs = error.get("attrs")
                if isinstance(attrs, dict):
                    for k, v in attrs.items():
                        if k == "response":
                            continue             # reconstructed as a shim below
                        try:
                            setattr(exc, k, v)
                        except Exception:
                            pass                 # read-only/property attr; skip
                    rinfo = attrs.get("response")
                    if isinstance(rinfo, dict):
                        try:
                            shim = _ReplayedResponseShim(
                                status_code=rinfo.get(
                                    "status_code", attrs.get("status_code")
                                ),
                                headers=rinfo.get("headers"),
                                body=attrs.get("body"),
                            )
                            setattr(exc, "response", shim)
                        except Exception:
                            pass                 # read-only .response; skip
                return exc
            except Exception:
                pass                             # fall through to plain ReplayedError
    return ReplayedError(original_type, message, step)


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

    def __reduce__(self) -> "tuple[Any, tuple[Any, ...]]":
        # See ReplayedError.__reduce__: the custom signature makes the default
        # exception pickling raise TypeError, which would mask the divergence
        # this class exists to report when it crosses a process boundary.
        return (DivergenceError, (self.step, self.reason, self.expected, self.got))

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
