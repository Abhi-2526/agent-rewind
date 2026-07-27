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
* Format v2 = v1 plus blob externalization: when `record(externalize=N)` is
  used, payload leaves >= N bytes are stored content-addressed under
  `<trace>.blobs/<sha256>` and the line carries
  {"__rewind_blob__": {"sha256":…, "bytes":…, "kind": "str"|"bytes"}}.
  The header gains {"blobs": {"threshold": N}} and `rewind_format: 2`, so a
  pre-v2 rewind refuses the file instead of serving marker dicts. Everything
  else (crash safety, line-per-event, sorting, redaction order) is untouched;
  fingerprints are computed over the FULL content before externalization, so
  replay identity is byte-identical with and without it.
* A whole finished trace may additionally be gzip'd (`rewind compact`);
  load/open sniff the magic bytes and read it transparently (eagerly).
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import io
import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from .errors import TraceFormatError

# Newest trace format this rewind can READ. Plain recordings still write v1
# (so they stay readable by older rewinds); a recording only becomes v2 when
# it uses a v2 feature (blob externalization), at which point an older reader
# must reject it loudly rather than mis-read the blob markers.
FORMAT_VERSION = 2
BASE_FORMAT_VERSION = 1

# Default object reprs embed the instance's memory address
# ("<Agent object at 0x104a2b3d0>"), which changes every process. Stripping
# it keeps the repr fallback -- and the fingerprint built from it -- stable
# across runs, so replaying an unchanged program does not spuriously diverge.
# Anchored to CPython's exact " at 0x..>" form so a custom __repr__ that puts
# meaningful hex in its output (e.g. "<Color 0xFF0000>") is left intact --
# collapsing that would make distinct objects share a fingerprint. (String
# request/response data is never affected: strings are primitives and are
# never repr'd. The one residual ambiguity -- a custom __repr__ that itself
# mimics the default "<X at 0xHEX>" shape -- is indistinguishable from a real
# address by pattern alone, and only affects the already-lossy repr fallback.)
_ADDR_RE = re.compile(r" at 0x[0-9A-Fa-f]+(?=>)")

Redactor = Callable[[Any], Any]
# A Normalizer canonicalizes a request BEFORE it is fingerprinted, so volatile
# fields (timestamps, uuids, per-run ids) can be dropped from a call's replay
# identity. Applied symmetrically at record and replay; unlike a Redactor it
# deliberately changes the fingerprint. Receives and returns the jsonable
# request.
Normalizer = Callable[[Any], Any]

# Streaming responses are recorded as {STREAM_KEY: [chunk, ...]}. If the
# caller aborted the stream early, STREAM_TRUNCATED_KEY is set: the trace
# contains exactly the chunks the agent consumed, not the full generation.
STREAM_KEY = "__rewind_stream__"
STREAM_TRUNCATED_KEY = "__rewind_stream_truncated__"
# A stream that raised AFTER yielding one or more chunks records those chunks
# plus this error marker in the body (not Event.error), so replay can re-yield
# the consumed chunks and then raise the same error at the same point -- exactly
# what the agent saw. A stream that failed BEFORE any chunk keeps Event.error
# (replay raises at stream-open, matching the live create-time failure).
STREAM_ERROR_KEY = "__rewind_stream_error__"
# Injected into a stream payload AT SERVE TIME ONLY (never written to disk):
# the recorded event's seq, so a replayed stream that re-raises a mid-stream
# error can report the real step instead of -1. Not part of the trace format.
STREAM_STEP_KEY = "__rewind_stream_step__"

# Payloads at or above the externalization threshold are stored as separate
# content-addressed files under `<trace>.blobs/<sha256>`, with this marker left
# in the event line: {"__rewind_blob__": {"sha256":…, "bytes": n, "kind":…}}.
# A vision agent that re-sends the same image every turn stores it ONCE.
# Traces that use the feature are written as format v2 (older rewinds reject
# them loudly instead of mis-reading the marker).
BLOB_KEY = "__rewind_blob__"

# Single-key marker dicts that `from_jsonable` revives (bytes markers to
# `bytes`, blob markers to their externalized content). A genuine marker is
# only ever produced by rewind itself; a USER dict that happens to have exactly
# this shape would be revived too (sentinel-namespace collision), so
# `to_jsonable` escapes any user dict whose sole key collides -- including the
# escape key itself -- wrapping it under _ESCAPE_KEY.
_REVIVED_MARKERS = frozenset({"__bytes_utf8__", "__bytes_hex__", BLOB_KEY})
_ESCAPE_KEY = "__rewind_literal__"

# Cap serialization recursion so a pathologically deep (but finite) payload
# degrades to a marker instead of raising RecursionError and killing the live
# run mid-record. Deep enough for any real request/response, far below the
# interpreter limit.
_MAX_DEPTH = 200


class LossySerializationWarning(UserWarning):
    """A recorded value could not be serialized faithfully."""


def _strip_addr(s: str) -> str:
    """Replace CPython's ` at 0x…` memory addresses so a repr is stable across
    processes (the same object gets a different address in each interpreter)."""
    return _ADDR_RE.sub(" at 0x…", s)


def stable_callable_name(fn: Any) -> str:
    """A process-stable identity name for a decorated callable.

    A plain function/method exposes `__qualname__`/`__name__`; a
    `functools.partial` or a callable class instance exposes neither, so the
    name would fall back to `repr(fn)` — which embeds a live memory address and
    makes the fingerprint (and Event.name) differ across processes, silently
    diverging an otherwise-identical replay. Strip the address so the fallback
    name is stable, matching how `to_jsonable` treats every other repr."""
    name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
    if name is not None:
        return str(name)
    return _strip_addr(repr(fn))


def _reorder_model_sets(py: Any, js: Any) -> Any:
    """Sort the json lists that pydantic produced from `set`/`frozenset` FIELDS.

    `model_dump(mode="json")` renders non-JSON scalars (AnyUrl, datetime, enum)
    as clean primitives, but flattens a set field to a HASH-ORDERED list — whose
    order is randomized per process, so the fingerprint would differ across
    interpreters and a valid record/replay run would spuriously diverge. A
    parallel `mode="python")` dump keeps those fields as real sets, so we can
    locate exactly the lists that came from a set and sort them, leaving every
    genuinely ordered list and every clean scalar untouched. `py` is the python
    dump (retains set-ness), `js` is the json dump (clean values)."""
    if isinstance(py, (set, frozenset)) and isinstance(js, list):
        return sorted(js, key=lambda e: json.dumps(e, sort_keys=True, default=repr))
    if isinstance(py, dict) and isinstance(js, dict):
        return {k: _reorder_model_sets(py.get(k), v) for k, v in js.items()}
    if isinstance(py, (list, tuple)) and isinstance(js, list) and len(py) == len(js):
        return [_reorder_model_sets(p, j) for p, j in zip(py, js)]
    return js


def to_jsonable(
    obj: Any,
    *,
    warn: bool = True,
    _escape: bool = True,
    _path: str = "$",
    _seen: frozenset[int] = frozenset(),
    _depth: int = 0,
) -> Any:
    """Convert an arbitrary object to JSON-serializable data.

    Fidelity ladder: primitives pass through; lists/tuples/dicts recurse;
    pydantic models and dataclasses are converted structurally; everything
    else degrades to {"__repr__": repr(obj)} with a warning.

    Self-referential containers (a dict/list that contains itself, common in
    framework state objects) are broken with a {"__cycle__": ...} marker, and
    excessively deep nesting with a {"__truncated__": ...} marker, instead of
    recursing forever / overflowing the stack.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        # NaN/Infinity/-Infinity have no portable JSON literal; a bare token
        # would make the line unparseable by strict parsers (node's JSON.parse)
        # and silently corrupt under others (jq turns NaN into null). Degrade to
        # a repr marker so the trace stays valid, human-inspectable JSON.
        if warn:
            warnings.warn(
                f"Value at {_path} is a non-finite float ({obj!r}); JSON has no "
                f"portable literal for it — recording its repr. Replay returns "
                f"the marker, not the float.",
                LossySerializationWarning,
                stacklevel=2,
            )
        return {"__repr__": repr(obj)}
    if _depth >= _MAX_DEPTH:
        if warn:
            warnings.warn(
                f"Value at {_path} nests deeper than {_MAX_DEPTH} levels; "
                f"recording a truncation marker below this point.",
                LossySerializationWarning,
                stacklevel=2,
            )
        return {"__truncated__": f"<max depth {_MAX_DEPTH} exceeded>"}
    if isinstance(obj, (list, tuple, dict)):
        if id(obj) in _seen:
            return {"__cycle__": f"<circular ref to {type(obj).__name__}>"}
        _seen = _seen | {id(obj)}
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                # A JSON key must be a string. `str(k)` is non-deterministic for
                # a set/frozenset key (hash-ordered repr) or a custom-object key
                # (its repr embeds a per-process memory address) — either makes
                # the fingerprint differ across processes. Canonicalize the key
                # through the same ladder as values (sets -> sorted list,
                # objects -> address-normalized repr marker), then encode any
                # non-string result as canonical JSON so the key string is
                # process-independent. `warn=warn` (not False): a key that
                # degrades to a repr is the same fidelity loss as a value that
                # does — the "you learn at record time" promise covers both.
                kc = to_jsonable(
                    k, warn=warn, _path=f"{_path}<key>", _seen=_seen, _depth=_depth + 1
                )
                sk = (
                    kc
                    if isinstance(kc, str)
                    else json.dumps(kc, sort_keys=True, separators=(",", ":"), default=repr)
                )
                if sk in out and warn:
                    # Two distinct keys (e.g. int 1 and str "1") collapse to the
                    # same JSON string key; JSON objects can't hold both, so one
                    # is lost. Surface it rather than dropping data silently.
                    warnings.warn(
                        f"Value at {_path}: distinct keys collapse to the same "
                        f"JSON key {sk!r}; only the last is kept.",
                        LossySerializationWarning,
                        stacklevel=2,
                    )
                out[sk] = to_jsonable(
                    v, warn=warn, _escape=_escape,
                    _path=f"{_path}.{sk}", _seen=_seen, _depth=_depth + 1,
                )
            if (
                _escape
                and len(out) == 1
                and next(iter(out)) in (_REVIVED_MARKERS | {_ESCAPE_KEY})
            ):
                # This user dict is shape-indistinguishable from a bytes marker
                # (or the escape key). Wrap it so from_jsonable returns it
                # verbatim instead of reviving it to bytes. A genuine bytes
                # marker never reaches here -- it comes from the bytes branch.
                # `_escape=False` disables this when re-canonicalizing already-
                # canonical data (redactor output): to_jsonable is not otherwise
                # idempotent on its OWN markers and would double-escape them.
                return {_ESCAPE_KEY: out}
            return out
        return [
            to_jsonable(
                x, warn=warn, _escape=_escape,
                _path=f"{_path}[{i}]", _seen=_seen, _depth=_depth + 1,
            )
            for i, x in enumerate(obj)
        ]
    if isinstance(obj, (set, frozenset)):
        # JSON has no set type. A set's iteration/repr order is derived from
        # element hashes, and CPython randomizes string (and bytes) hashing per
        # process (PYTHONHASHSEED), so the SAME set serializes to a DIFFERENT
        # order in a fresh interpreter. Recording that order — or the repr —
        # makes fingerprint() unstable across processes and a valid
        # record-now/replay-later run spuriously diverges. Canonicalize to a
        # SORTED list so the serialization is process-independent. This mirrors
        # tuple -> list: a type canonicalization, not a value change, so (like
        # tuples) it does not warn. Sort by each element's canonical JSON, which
        # is deterministic and total across mixed/unorderable element types.
        items = [
            to_jsonable(
                x, warn=warn, _escape=_escape,
                _path=f"{_path}{{}}", _seen=_seen, _depth=_depth + 1,
            )
            for x in obj
        ]
        items.sort(key=lambda e: json.dumps(e, sort_keys=True, default=repr))
        return items
    if hasattr(obj, "model_dump"):  # pydantic v2, incl. OpenAI/Anthropic SDK types
        # Prefer JSON mode: it renders pydantic's own non-JSON-native types
        # (AnyUrl, datetime, enum, bytes) as JSON primitives, so e.g. an mcp
        # ReadResourceResult's `contents[].uri` (an AnyUrl) round-trips instead
        # of degrading to a lossy repr. Fall back to a plain dump for a
        # `model_dump` that doesn't accept `mode` (pydantic v1 / custom).
        try:
            try:
                dumped = obj.model_dump(mode="json")
            except TypeError:  # a model_dump without a `mode` kwarg (v1/custom)
                dumped = obj.model_dump()
            else:
                # json mode flattens set FIELDS to hash-ordered lists (unstable
                # across processes). Re-derive their order from a parallel python
                # dump (which keeps sets as sets), sorting only those lists.
                try:
                    dumped = _reorder_model_sets(obj.model_dump(mode="python"), dumped)
                except Exception:  # pragma: no cover - best effort
                    pass
            return to_jsonable(
                dumped, warn=warn, _escape=_escape,
                _path=_path, _seen=_seen, _depth=_depth,
            )
        except Exception:  # pragma: no cover - defensive
            pass
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(
            dataclasses.asdict(obj), warn=warn, _escape=_escape,
            _path=_path, _seen=_seen, _depth=_depth,
        )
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
    # Strip memory addresses so the fallback is stable across processes.
    return {"__repr__": _strip_addr(repr(obj))}


def from_jsonable(obj: Any, blobs: "Callable[[str], bytes] | None" = None) -> Any:
    """Reverse the LOSSLESS markers `to_jsonable` produces, so a replayed
    response is the same type it was at record time.

    Only exact markers are revived: `bytes` markers, and — when a `blobs`
    resolver is supplied — externalized blob markers (resolved to their
    original str/bytes content; a missing blob raises TraceFormatError, never
    a silent None). The lossy markers (`__repr__`, `__cycle__`,
    `__truncated__`) are left as-is because the original object cannot be
    reconstructed. A marker is only honoured when the dict is EXACTLY
    `{marker: …}`, so ordinary data that merely contains a similarly-named key
    is untouched.
    """
    if isinstance(obj, list):
        return [from_jsonable(x, blobs) for x in obj]
    if isinstance(obj, dict):
        if len(obj) == 1:
            inner = obj.get(_ESCAPE_KEY)
            if isinstance(inner, dict):
                # An escaped user dict: return it verbatim (recursing only into
                # its VALUES), NOT reviving its marker-shaped top level.
                return {k: from_jsonable(v, blobs) for k, v in inner.items()}
            blob = obj.get(BLOB_KEY)
            if isinstance(blob, dict) and blobs is not None:
                return _revive_blob(blob, blobs)
            if isinstance(obj.get("__bytes_utf8__"), str):
                return obj["__bytes_utf8__"].encode("utf-8")
            if isinstance(obj.get("__bytes_hex__"), str):
                try:
                    return bytes.fromhex(obj["__bytes_hex__"])
                except ValueError:
                    return obj  # not a real hex marker: leave it
        return {k: from_jsonable(v, blobs) for k, v in obj.items()}
    return obj


# -- blob externalization (format v2) ----------------------------------------


def blob_dir_for(path: "str | Path") -> Path:
    """The content-addressed blob directory that belongs to a trace file.

    A compacted trace (`run.rewind.gz`, see `rewind compact`) keeps using the
    original `run.rewind.blobs/` directory -- compaction gzips the event lines
    only; blobs are already binary and stay where they are."""
    s = str(path)
    if s.endswith(".gz"):
        s = s[:-3]
    return Path(s + ".blobs")


def _write_blob(blob_dir: Path, raw: bytes) -> str:
    """Store `raw` content-addressed under blob_dir; returns its sha256 hex.
    Existing content is never rewritten (that IS the dedupe: a repeated image
    costs one file however many events reference it); new content lands via
    tmp-file + atomic rename so concurrent recorders converge safely."""
    sha = hashlib.sha256(raw).hexdigest()
    target = blob_dir / sha
    if not target.exists():
        blob_dir.mkdir(parents=True, exist_ok=True)
        tmp = blob_dir / f".{sha}.{os.getpid()}.tmp"
        tmp.write_bytes(raw)
        os.replace(tmp, target)
    return sha


def externalize_blobs(payload: Any, blob_dir: Path, threshold: int) -> Any:
    """Replace large leaves in an already-canonicalized, already-redacted
    payload with content-addressed blob markers, writing each unique blob once.

    Runs AFTER fingerprinting and redaction (see Session._append), so a call's
    replay identity is computed over the full content — identical with and
    without externalization — and the redactor always sees the real payload.
    Strings >= threshold chars and bytes markers >= threshold raw bytes are
    externalized; an `_ESCAPE_KEY`-wrapped user dict keeps its wrapper and its
    own shape is never reinterpreted (only its values are walked), preserving
    the sentinel-collision guarantees to_jsonable set up."""

    def marker(raw: bytes, kind: str) -> dict[str, Any]:
        return {BLOB_KEY: {
            "sha256": _write_blob(blob_dir, raw), "bytes": len(raw), "kind": kind,
        }}

    def walk(obj: Any) -> Any:
        if isinstance(obj, str):
            if len(obj) >= threshold:
                return marker(obj.encode("utf-8"), "str")
            return obj
        if isinstance(obj, list):
            return [walk(x) for x in obj]
        if isinstance(obj, dict):
            if len(obj) == 1:
                inner = obj.get(_ESCAPE_KEY)
                if isinstance(inner, dict):
                    return {_ESCAPE_KEY: {k: walk(v) for k, v in inner.items()}}
                b = obj.get("__bytes_utf8__")
                if isinstance(b, str) and len(b) >= threshold:
                    return marker(b.encode("utf-8"), "bytes")
                h = obj.get("__bytes_hex__")
                if isinstance(h, str) and len(h) // 2 >= threshold:
                    try:
                        return marker(bytes.fromhex(h), "bytes")
                    except ValueError:
                        return obj  # not a real hex marker: leave it inline
            return {k: walk(v) for k, v in obj.items()}
        return obj

    return walk(payload)


def _revive_blob(marker: dict[str, Any], resolve: "Callable[[str], bytes]") -> Any:
    sha = marker.get("sha256")
    kind = marker.get("kind")
    if not isinstance(sha, str):
        raise TraceFormatError(f"malformed blob marker (no sha256): {marker!r}")
    raw = resolve(sha)
    if kind == "str":
        return raw.decode("utf-8")
    if kind == "bytes":
        return raw
    raise TraceFormatError(
        f"blob {sha[:12]}… has unknown kind {kind!r}; this trace was written "
        f"by a newer rewind — upgrade to replay it."
    )


def resolve_blobs(payload: Any, resolve: "Callable[[str], bytes] | None") -> Any:
    """Inverse of `externalize_blobs`: put externalized content back INLINE.

    Returns the payload in exactly the shape it would have had if the trace had
    been recorded without `externalize=` -- a "str" blob becomes the string, a
    "bytes" blob becomes the same `__bytes_utf8__`/`__bytes_hex__` marker
    `to_jsonable` would have written. That equivalence is the point: matching,
    diffing, and display can all treat a v2 trace exactly like a v1 one.

    Distinct from `from_jsonable`, which additionally revives bytes markers to
    real `bytes` -- correct when SERVING a response to the agent, wrong for the
    read-side paths here, where the incoming side still carries markers and any
    asymmetry would register as a spurious difference.

    Best effort: a marker whose blob cannot be read is left in place rather than
    raising, so a viewer never crashes on a trace whose `.blobs/` directory went
    missing. Replay itself still fails loudly on that (see `blob_resolver`).
    """
    if resolve is None:
        return payload

    def inline(marker: dict[str, Any]) -> Any:
        raw = resolve(str(marker["sha256"]))
        if marker.get("kind") == "str":
            return raw.decode("utf-8")
        try:
            return {"__bytes_utf8__": raw.decode("utf-8")}
        except UnicodeDecodeError:
            return {"__bytes_hex__": raw.hex()}

    def walk(obj: Any) -> Any:
        if isinstance(obj, list):
            return [walk(x) for x in obj]
        if isinstance(obj, dict):
            if len(obj) == 1:
                blob = obj.get(BLOB_KEY)
                if isinstance(blob, dict) and isinstance(blob.get("sha256"), str):
                    try:
                        return inline(blob)
                    except Exception:
                        return obj  # unreadable blob: leave the marker visible
            return {k: walk(v) for k, v in obj.items()}
        return obj

    return walk(payload)


def iter_blob_shas(payload: Any) -> "Iterator[str]":
    """Yield every blob sha a canonicalized payload references (for copying a
    trace's blobs alongside it — dump(), fork(save_as=…))."""
    if isinstance(payload, list):
        for x in payload:
            yield from iter_blob_shas(x)
    elif isinstance(payload, dict):
        if len(payload) == 1:
            blob = payload.get(BLOB_KEY)
            if isinstance(blob, dict) and isinstance(blob.get("sha256"), str):
                yield blob["sha256"]
                return
        for v in payload.values():
            yield from iter_blob_shas(v)


def copy_event_blobs(ev: "Event", src: Path, dest: Path) -> None:
    """Copy the blobs one event references from `src` to `dest` (skipping
    content that is already there — content addressing makes this idempotent)."""
    for payload in (ev.request, ev.response, ev.error):
        for sha in iter_blob_shas(payload):
            if not (dest / sha).exists():
                _write_blob(dest, (src / sha).read_bytes())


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
    kind: str  # "llm" | "tool" | "memory"
    name: str
    fingerprint: str
    request: Any
    response: Any = None
    error: dict[str, Any] | None = None  # {"type","message","module","qualname","attrs"}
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


@dataclass(frozen=True)
class EventMeta:
    """The matching-relevant skeleton of one event: everything positional
    matchers and the parallel matcher read, plus where the full line lives on
    disk. ~200 bytes per event regardless of payload size — the lazy loading
    path keeps only these in memory and hydrates full Events on demand."""

    seq: int
    kind: str
    name: str
    fingerprint: str
    offset: int  # byte offset of the event line in the trace file
    length: int  # byte length of the line (incl. newline)


class LazyEventList(Sequence[Event]):
    """Sequence view over a trace file's events, hydrating on access.

    Presents the same surface as the eager `trace.events` list (index, slice,
    len, iterate — plus the no-op `sort()` and in-memory `append()` the
    session lifecycle uses), but holds only `EventMeta` skeletons; indexing
    reads that one line back off disk (stateless `seek+read` per hydration,
    so concurrent replay threads need no shared-handle lock) through a small
    LRU. Iteration hydrates one event at a time — `rewind stats` over a
    multi-GB trace runs in O(1) memory. Third-party Matcher implementations
    that index `trace.events` keep working unchanged; ParallelMatcher runs on
    the skeletons (`trace.metas`) so identity scans never hydrate bodies.
    """

    def __init__(self, path: Path, metas: list[EventMeta], cache_size: int = 64) -> None:
        self._path = path
        self._metas = metas
        self._cache: dict[int, Event] = {}  # insertion-ordered: dict as LRU
        self._cache_size = cache_size
        # Live appends (a fork's in-flight bookkeeping) live in memory only.
        self._tail: list[Event] = []

    @property
    def metas(self) -> list[EventMeta]:
        return self._metas

    def __len__(self) -> int:
        return len(self._metas) + len(self._tail)

    def _hydrate(self, i: int) -> Event:
        cached = self._cache.get(i)
        if cached is not None:
            self._cache.pop(i)
            self._cache[i] = cached  # refresh recency
            return cached
        m = self._metas[i]
        with open(self._path, "rb") as f:
            f.seek(m.offset)
            raw = f.read(m.length)
        ev = Event.from_dict(json.loads(raw))
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[i] = ev
        return ev

    def __getitem__(self, i: "int | slice") -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        if i < len(self._metas):
            return self._hydrate(i)
        return self._tail[i - len(self._metas)]

    def __iter__(self) -> Iterator[Event]:
        for i in range(len(self._metas)):
            yield self._hydrate(i)
        yield from self._tail

    def append(self, ev: Event) -> None:
        self._tail.append(ev)

    def sort(self, *, key: Any = None) -> None:
        # The skeleton scan already sorted by seq (and warned on gaps); a
        # session close() sorting a lazy trace is a no-op unless live appends
        # arrived, which only the in-memory tail needs.
        self._tail.sort(key=lambda e: e.seq)


@dataclass
class Trace:
    """An in-memory trace: header metadata plus ordered events.

    Plain traces are format v1. `blobs_threshold` being set marks a v2 trace
    whose large payloads live content-addressed under `blob_dir`
    (`<trace>.blobs/`); `blob_resolver()` hands replay a loud-on-missing
    reader for them.
    """

    version: int = BASE_FORMAT_VERSION
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)
    events: "list[Event] | LazyEventList" = field(default_factory=list)
    blobs_threshold: "int | None" = None
    blob_dir: "Path | None" = None

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    @property
    def metas(self) -> "Sequence[EventMeta | Event]":
        """The matching skeleton: seq/kind/name/fingerprint per event, with no
        payload bodies attached. On a lazily-opened trace these are EventMeta
        records; on an eager trace the Events themselves serve (they expose
        the same attributes). Identity scans (ParallelMatcher) run over this,
        so they never hydrate bodies."""
        if isinstance(self.events, LazyEventList):
            return self.events.metas
        return self.events

    def header(self) -> dict[str, Any]:
        header: dict[str, Any] = {
            "rewind_format": self.version,
            "created_at": self.created_at,
            # Route meta through the same fidelity ladder as events: this
            # stringifies non-string keys and degrades odd values to their
            # repr, so an arbitrary meta dict can never crash the header write.
            # _escape=False: meta is never revived (from_jsonable applies only to
            # event responses), so marker-shaped meta needs no escaping -- and
            # escaping here is not idempotent, so a load->dump cycle would add a
            # fresh __rewind_literal__ layer every save and grow without bound.
            "meta": to_jsonable(self.meta, warn=False, _escape=False),
        }
        if self.blobs_threshold is not None:
            header["blobs"] = {"threshold": self.blobs_threshold}
        return header

    def blob_resolver(self) -> "Callable[[str], bytes] | None":
        """A sha -> bytes reader over this trace's blob directory, or None for
        traces without externalized content. Missing content fails LOUDLY: the
        blob dir travels with the trace file, and a replay that silently
        substituted None for an image would be a lie."""
        if self.blob_dir is None:
            return None
        blob_dir = self.blob_dir

        def resolve(sha: str) -> bytes:
            p = blob_dir / sha
            try:
                return p.read_bytes()
            except OSError as e:
                raise TraceFormatError(
                    f"missing blob {sha[:12]}… (expected at {p}): this trace "
                    f"references externalized content — keep/move the "
                    f"'{blob_dir.name}' directory alongside the trace file."
                ) from e

        return resolve

    def _copy_blobs_to(self, dest: "str | Path") -> None:
        """Copy every blob this trace's events reference into `dest`'s blob
        directory (content-addressed: already-present blobs are skipped)."""
        if self.blob_dir is None:
            return
        dest_dir = blob_dir_for(dest)
        for ev in self.events:  # lazy traces hydrate one event at a time here
            copy_event_blobs(ev, self.blob_dir, dest_dir)

    # -- persistence ----------------------------------------------------

    def dump(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            self.write_header(f)
            for ev in self.events:
                write_event(f, ev)
        # A v2 trace is (file + blob dir); a dump that left the blobs behind
        # would produce a trace that fails loudly on first hydration.
        self._copy_blobs_to(path)

    def write_header(self, f: io.TextIOBase) -> None:
        # default=repr mirrors write_event: a non-JSON value in meta (a Path,
        # a datetime) degrades to its repr instead of crashing the run.
        f.write(json.dumps(self.header(), separators=(",", ":"), default=repr) + "\n")
        f.flush()

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        path = Path(path)
        if not path.exists():
            raise TraceFormatError(f"trace file not found: {path}")
        if _is_gzipped(path):
            # A compacted trace (`rewind compact`): same format, gzip'd.
            try:
                with gzip.open(path, "rt", encoding="utf-8") as gf:
                    return cls._load_open(path, gf)
            except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as e:
                raise TraceFormatError(
                    f"{path}: corrupt gzip trace: {e}"
                ) from e
        with open(path, "r", encoding="utf-8") as f:
            try:
                return cls._load_open(path, f)
            except UnicodeDecodeError as e:
                raise TraceFormatError(
                    f"{path}: not valid UTF-8 text (binary or corrupt file): {e}"
                ) from e

    @classmethod
    def open(cls, path: str | Path) -> "Trace":
        """Open a trace LAZILY: one scan builds the per-event skeleton
        (EventMeta) and byte offsets; payload bodies stay on disk and hydrate
        on access (see LazyEventList). Same tolerance and warnings as `load`
        (torn final line, seq gaps); memory is O(events), not O(bytes) --
        which is what makes replaying a multi-GB inline-payload trace viable.
        `replay()`/`fork()` and the CLI open traces this way.

        Gzip'd (compacted) traces have no random access, so they fall back to
        an eager load -- compaction is for archival traces, which are small."""
        path = Path(path)
        if not path.exists():
            raise TraceFormatError(f"trace file not found: {path}")
        if _is_gzipped(path):
            return cls.load(path)
        with open(path, "rb") as f:
            first = f.readline()
            if not first.strip():
                raise TraceFormatError(f"{path}: empty file, not a rewind trace")
            try:
                header = json.loads(first)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise TraceFormatError(f"{path}: invalid header line: {e}") from e
            if not isinstance(header, dict):
                raise TraceFormatError(f"{path}: header line is not a JSON object")
            trace = cls._from_header(path, header)

            metas: list[EventMeta] = []
            offset = f.tell()
            lineno = 1
            while True:
                line = f.readline()
                if not line:
                    break
                lineno += 1
                start, offset = offset, offset + len(line)
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                    if not isinstance(parsed, dict):
                        raise TypeError("event line is not a JSON object")
                    seq = parsed.get("seq")
                    if not isinstance(seq, int) or isinstance(seq, bool):
                        raise TypeError(
                            f"event 'seq' must be an integer, got "
                            f"{type(seq).__name__}"
                        )
                    for _f in ("kind", "name", "fingerprint"):
                        if not isinstance(parsed.get(_f), str):
                            raise TypeError(
                                f"event {_f!r} must be a string, got "
                                f"{type(parsed.get(_f)).__name__}"
                            )
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    if line.endswith(b"\n"):
                        raise TraceFormatError(
                            f"{path}:{lineno}: corrupt event line"
                        ) from None
                    warnings.warn(
                        f"{path}: truncated final line (recorder likely crashed "
                        f"mid-write); loaded {len(metas)} complete events.",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
                metas.append(EventMeta(
                    seq=seq, kind=parsed["kind"], name=parsed["name"],
                    fingerprint=parsed["fingerprint"],
                    offset=start, length=len(line),
                ))
        metas.sort(key=lambda m: m.seq)
        for i, m in enumerate(metas):
            if m.seq != i:
                warnings.warn(
                    f"{path}: event seqs are not contiguous (expected {i}, found "
                    f"{m.seq}); an event is missing -- likely a concurrent run "
                    f"that crashed mid-flight. Positional replay (strict/ordered) "
                    f"will desync past this point; use match='parallel' or "
                    f"re-record.",
                    UserWarning,
                    stacklevel=2,
                )
                break
        trace.events = LazyEventList(path, metas)
        return trace

    @classmethod
    def _from_header(cls, path: Path, header: dict[str, Any]) -> "Trace":
        """Validate a parsed header and build the (event-less) Trace for it --
        shared by the eager and lazy loaders so version gating, meta checks,
        and blob-dir resolution can never drift apart."""
        if "rewind_format" not in header:
            raise TraceFormatError(f"{path}: missing 'rewind_format' in header")
        version = header["rewind_format"]
        if not isinstance(version, int) or isinstance(version, bool):
            raise TraceFormatError(
                f"{path}: 'rewind_format' must be an integer, got "
                f"{type(version).__name__} {version!r}"
            )
        if version > FORMAT_VERSION:
            raise TraceFormatError(
                f"{path}: trace format v{version} is newer than this rewind "
                f"(supports up to v{FORMAT_VERSION}). Upgrade rewind."
            )
        meta = header.get("meta", {})
        if not isinstance(meta, dict):
            raise TraceFormatError(
                f"{path}: header 'meta' must be an object, got "
                f"{type(meta).__name__}"
            )
        blobs = header.get("blobs")
        threshold = blobs.get("threshold") if isinstance(blobs, dict) else None
        return cls(
            version=version,
            created_at=header.get("created_at", 0.0),
            meta=meta,
            blobs_threshold=threshold if isinstance(threshold, int) else None,
            # Resolve the blob dir when the header declares the feature, or
            # tolerantly when the directory simply exists next to the file.
            blob_dir=(
                blob_dir_for(path)
                if isinstance(blobs, dict) or blob_dir_for(path).is_dir()
                else None
            ),
        )

    @classmethod
    def _load_open(cls, path: Path, f: io.TextIOBase) -> "Trace":
        first = f.readline()
        if not first.strip():
            raise TraceFormatError(f"{path}: empty file, not a rewind trace")
        try:
            header = json.loads(first)
        except json.JSONDecodeError as e:
            raise TraceFormatError(f"{path}: invalid header line: {e}") from e
        if not isinstance(header, dict):
            raise TraceFormatError(f"{path}: header line is not a JSON object")
        trace = cls._from_header(path, header)
        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
                if not isinstance(parsed, dict):
                    raise TypeError("event line is not a JSON object")
                ev = Event.from_dict(parsed)
                if not isinstance(ev.seq, int) or isinstance(ev.seq, bool):
                    # A non-integer seq is valid JSON but breaks the seq sort
                    # below; treat the line as corrupt rather than crashing raw.
                    raise TypeError(
                        f"event 'seq' must be an integer, got "
                        f"{type(ev.seq).__name__}"
                    )
                # kind/name/fingerprint drive matching/replay; a non-string one
                # is corrupt and would crash render/CLI/matchers downstream.
                for _f in ("kind", "name", "fingerprint"):
                    if not isinstance(getattr(ev, _f), str):
                        raise TypeError(
                            f"event {_f!r} must be a string, got "
                            f"{type(getattr(ev, _f)).__name__}"
                        )
                trace.events.append(ev)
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
        # Concurrent calls are written in COMPLETION order (each event is
        # flushed as it finishes, for crash safety) but seq is assigned at call
        # START. Restore seq order here so the "events[i].seq == i" invariant
        # every positional matcher relies on holds.
        trace.events.sort(key=lambda e: e.seq)
        # A gap in the seqs means an event is genuinely missing -- a concurrent
        # run that crashed while a middle-seq call was still in flight (later
        # seqs already flushed). After the sort that leaves events[i].seq != i,
        # which would SILENTLY desync positional replay. Surface it.
        for i, ev in enumerate(trace.events):
            if ev.seq != i:
                warnings.warn(
                    f"{path}: event seqs are not contiguous (expected {i}, found "
                    f"{ev.seq}); an event is missing -- likely a concurrent run "
                    f"that crashed mid-flight. Positional replay (strict/ordered) "
                    f"will desync past this point; use match='parallel' or "
                    f"re-record.",
                    UserWarning,
                    stacklevel=2,
                )
                break
        return trace


def write_event(f: io.TextIOBase, ev: Event) -> None:
    """Append one event line and flush -- crash safety over throughput (v0)."""
    f.write(json.dumps(ev.to_dict(), separators=(",", ":"), default=repr) + "\n")
    f.flush()


def _is_gzipped(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


