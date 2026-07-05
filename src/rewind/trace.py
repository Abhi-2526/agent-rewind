"""Trace format: versioned, append-only, crash-safe, diffable.

Format decisions (deliberate, documented for future contributors):

* JSON-lines, not a binary format. Traces must be human-inspectable
  (`less run.rewind` works), git-diffable, and dependency-free to parse.
  Compression/msgpack can arrive later behind the same load/dump API,
  keyed off the header.
* Line 1 is a header object with a format version. Everything after is
  one event per line, in order. Versioning the header means we can
  migrate old traces forever -- a debugger that can't open last month's
  trace is useless.
* Events are flushed line-by-line at record time. If the agent crashes
  mid-run (exactly when you need the trace), everything up to the crash
  is already on disk. `load()` tolerates a truncated final line for the
  same reason.
* Requests/responses are canonicalized to JSON-able data via
  `to_jsonable`. Anything non-serializable is stored as {"__repr__": ...}
  and a LossySerializationWarning is emitted AT RECORD TIME -- the user
  learns about fidelity loss when they can still fix it, not during
  replay when it is too late.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from .errors import TraceFormatError

FORMAT_VERSION = 1

Redactor = Callable[[Any], Any]

# Streaming responses are recorded as {STREAM_KEY: [chunk, ...]}. If the
# caller aborted the stream early, STREAM_TRUNCATED_KEY is set: the trace
# contains exactly the chunks the agent consumed, not the full generation.
STREAM_KEY = "__rewind_stream__"
STREAM_TRUNCATED_KEY = "__rewind_stream_truncated__"


class LossySerializationWarning(UserWarning):
    """A recorded value could not be serialized faithfully."""


def to_jsonable(obj: Any, *, warn: bool = True, _path: str = "$") -> Any:
    """Convert an arbitrary object to JSON-serializable data.

    Fidelity ladder: primitives pass through; lists/tuples/dicts recurse;
    pydantic models and dataclasses are converted structurally; everything
    else degrades to {"__repr__": repr(obj)} with a warning.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x, warn=warn, _path=f"{_path}[{i}]") for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        return {
            str(k): to_jsonable(v, warn=warn, _path=f"{_path}.{k}") for k, v in obj.items()
        }
    if hasattr(obj, "model_dump"):  # pydantic v2, incl. OpenAI/Anthropic SDK types
        try:
            return to_jsonable(obj.model_dump(), warn=warn, _path=_path)
        except Exception:  # pragma: no cover - defensive
            pass
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj), warn=warn, _path=_path)
    if isinstance(obj, bytes):
        try:
            return {"__bytes_utf8__": obj.decode("utf-8")}
        except UnicodeDecodeError:
            return {"__bytes_hex__": obj.hex()}
    if warn:
        warnings.warn(
            f"Value at {_path} of type {type(obj).__name__} is not JSON-serializable; "
            f"recording its repr. Replay will return the repr, not the object. "
            f"Return JSON-able data from tools/LLM wrappers for faithful replay.",
            LossySerializationWarning,
            stacklevel=2,
        )
    return {"__repr__": repr(obj)}


def fingerprint(kind: str, name: str, request: Any) -> str:
    """Stable identity of a call: what was asked, of what, with which payload."""
    canonical = json.dumps(
        {"kind": kind, "name": name, "request": request},
        sort_keys=True,
        separators=(",", ":"),
        default=repr,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class Event:
    """One intercepted call: an LLM request or a tool invocation."""

    seq: int
    kind: str  # "llm" | "tool"
    name: str
    fingerprint: str
    request: Any
    response: Any = None
    error: dict[str, str] | None = None  # {"type": ..., "message": ...}
    duration_ms: float = 0.0
    ts: float = field(default_factory=time.time)
    live: bool = False  # True for events produced live during a fork's suffix

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def summary(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "request": self.request}


@dataclass
class Trace:
    """An in-memory trace: header metadata plus ordered events."""

    version: int = FORMAT_VERSION
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    def header(self) -> dict[str, Any]:
        return {
            "rewind_format": self.version,
            "created_at": self.created_at,
            "meta": self.meta,
        }

    # -- persistence ----------------------------------------------------

    def dump(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            self.write_header(f)
            for ev in self.events:
                write_event(f, ev)

    def write_header(self, f: io.TextIOBase) -> None:
        f.write(json.dumps(self.header(), separators=(",", ":")) + "\n")
        f.flush()

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        path = Path(path)
        if not path.exists():
            raise TraceFormatError(f"trace file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            first = f.readline()
            if not first.strip():
                raise TraceFormatError(f"{path}: empty file, not a rewind trace")
            try:
                header = json.loads(first)
            except json.JSONDecodeError as e:
                raise TraceFormatError(f"{path}: invalid header line: {e}") from e
            if "rewind_format" not in header:
                raise TraceFormatError(f"{path}: missing 'rewind_format' in header")
            version = header["rewind_format"]
            if version > FORMAT_VERSION:
                raise TraceFormatError(
                    f"{path}: trace format v{version} is newer than this rewind "
                    f"(supports up to v{FORMAT_VERSION}). Upgrade rewind."
                )
            trace = cls(
                version=version,
                created_at=header.get("created_at", 0.0),
                meta=header.get("meta", {}),
            )
            for lineno, line in enumerate(f, start=2):
                if not line.strip():
                    continue
                try:
                    trace.events.append(Event.from_dict(json.loads(line)))
                except (json.JSONDecodeError, TypeError):
                    if line.endswith("\n"):
                        raise TraceFormatError(
                            f"{path}:{lineno}: corrupt event line"
                        ) from None
                    # No trailing newline: the recorder died mid-write.
                    # Keep everything before it -- that is the whole point
                    # of crash-safe recording.
                    warnings.warn(
                        f"{path}: truncated final line (recorder likely crashed "
                        f"mid-write); loaded {len(trace.events)} complete events.",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
        # Concurrent async calls are written in COMPLETION order (each event
        # is flushed as it finishes, for crash safety) but seq is assigned at
        # call START. Restore seq order here so the "events[i].seq == i"
        # invariant every positional matcher relies on holds.
        trace.events.sort(key=lambda e: e.seq)
        return trace


def write_event(f: io.TextIOBase, ev: Event) -> None:
    """Append one event line and flush -- crash safety over throughput (v0)."""
    f.write(json.dumps(ev.to_dict(), separators=(",", ":"), default=repr) + "\n")
    f.flush()


