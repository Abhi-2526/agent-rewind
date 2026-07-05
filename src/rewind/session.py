"""Sessions: the state machine behind record / replay / fork.

Concurrency model: sync calls hold a session-wide re-entrant lock across
the live call, so threaded record is serialized (correct over fast).
Async calls take the lock only to assign seq (call-start order) and to
append the finished event; the await itself runs unlocked, so concurrent
LLM calls really overlap at record time. Events therefore land on disk
in COMPLETION order with call-start seqs -- `Trace.load` re-sorts by seq
so replay sees start order. For runs whose concurrent ordering is
nondeterministic, use `match="parallel"` (identity-based serving).

Context propagation: the current session lives in a contextvars.ContextVar,
so async tasks spawned within a `with rewind.record(...)` block inherit it,
and nothing leaks across unrelated asyncio tasks or threads that opt out.
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator

from .errors import ReplayedError
from .matching import Matcher, get_matcher
from .trace import (
    STREAM_KEY,
    STREAM_TRUNCATED_KEY,
    Event,
    Redactor,
    Trace,
    fingerprint,
    to_jsonable,
    write_event,
)

_current: contextvars.ContextVar["Session | None"] = contextvars.ContextVar(
    "rewind_session", default=None
)


def current_session() -> "Session | None":
    return _current.get()


class Mode(enum.Enum):
    RECORD = "record"
    REPLAY = "replay"


class UnconsumedEventsWarning(UserWarning):
    """Replay finished but the trace had more events than the run consumed."""


class StreamRecorder:
    """A live stream being recorded chunk-by-chunk (a deferred event).

    Streaming calls can't be recorded like ordinary calls -- the response
    isn't known until the caller finishes consuming it. The recorder holds
    a reserved seq (call-start order) and collects chunks as the caller
    pulls them; `finalize()` appends the event when the stream ends, by
    exhaustion, close(), an error, or session close. The trace therefore
    contains exactly what the agent actually consumed: aborting a stream
    halfway records (and later replays) the truncated stream it really saw.
    """

    def __init__(
        self,
        session: "Session",
        seq: int,
        kind: str,
        name: str,
        fp: str,
        request: Any,
        live: bool,
    ) -> None:
        self._session = session
        self._seq = seq
        self._kind = kind
        self._name = name
        self._fp = fp
        self._request = request
        self._live = live
        self._t0 = time.perf_counter()
        self._done = False
        self.chunks: list[Any] = []

    def add(self, chunk: Any) -> None:
        if not self._done:
            self.chunks.append(chunk)

    def finalize(
        self, *, truncated: bool = False, error: Exception | None = None
    ) -> None:
        """Append the event. Idempotent: the first call wins."""
        with self._session._lock:
            if self._done:
                return
            self._done = True
            self._session._pending_streams.discard(self)
        duration = (time.perf_counter() - self._t0) * 1000
        if error is not None:
            ev = Event(
                seq=self._seq, kind=self._kind, name=self._name,
                fingerprint=self._fp, request=self._request,
                error={"type": type(error).__name__, "message": str(error)},
                duration_ms=duration, live=self._live,
            )
        else:
            response: dict[str, Any] = {
                STREAM_KEY: self._session._redacted(to_jsonable(self.chunks))
            }
            if truncated:
                response[STREAM_TRUNCATED_KEY] = True
            ev = Event(
                seq=self._seq, kind=self._kind, name=self._name,
                fingerprint=self._fp, request=self._request,
                response=response, duration_ms=duration, live=self._live,
            )
        self._session._append(ev, self._live)


class Session:
    def __init__(
        self,
        mode: Mode,
        *,
        trace: Trace | None = None,
        matcher: Matcher | None = None,
        redact: Redactor | None = None,
        live_from: int | None = None,
        write_path: str | Path | None = None,
        on_step: "Callable[[Event], None] | None" = None,
        break_at: int | None = None,
    ) -> None:
        self.mode = mode
        self.trace = trace if trace is not None else Trace()
        self.matcher = matcher
        self.redact = redact
        # In replay mode, calls with seq >= live_from go live (fork semantics).
        # None means "never go live" (pure replay).
        self.live_from = live_from
        # Debugger hooks (replay only): on_step fires for every event served
        # from the trace; break_at drops into the Python debugger (via the
        # standard breakpoint() / PYTHONBREAKPOINT machinery) just before
        # the response for that step is returned to the agent.
        self.on_step = on_step
        self.break_at = break_at
        self.cursor = 0
        # Events produced live during a fork's suffix, kept separately so the
        # user can inspect "what happened after my intervention".
        self.new_events: list[Event] = []
        # Streams currently being recorded; finalized on session close if
        # the caller abandoned them without exhausting or closing.
        self._pending_streams: set[StreamRecorder] = set()
        self._lock = threading.RLock()
        self._file = None
        self._write_path = Path(write_path) if write_path else None

    # -- lifecycle -------------------------------------------------------

    def open_for_write(self) -> None:
        if self._write_path is None:
            return
        self._write_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._write_path, "w", encoding="utf-8")
        self.trace.write_header(self._file)

    def close(self) -> None:
        # Streams the caller abandoned mid-consumption: record what was seen.
        for rec in list(self._pending_streams):
            rec.finalize(truncated=True)
        # Concurrent async calls append in completion order; keep the
        # in-memory view consistent with what Trace.load would return.
        self.trace.events.sort(key=lambda e: e.seq)
        self.new_events.sort(key=lambda e: e.seq)
        if self._file is not None:
            self._file.close()
            self._file = None

    # -- core interception ------------------------------------------------

    def handle(self, kind: str, name: str, request: Any, live_fn: Callable[[], Any]) -> Any:
        with self._lock:
            req = to_jsonable(request)
            if self.redact is not None:
                req = self.redact(req)
            fp = fingerprint(kind, name, req)

            if self.mode is Mode.RECORD:
                return self._record_call(kind, name, req, fp, live_fn)

            # REPLAY: either serve from trace or go live past the fork point.
            if self.live_from is not None and self.cursor >= self.live_from:
                return self._live_during_fork(kind, name, req, fp, live_fn)
            return self._serve_from_trace(kind, name, req, fp)

    async def handle_async(
        self, kind: str, name: str, request: Any, live_fn: Callable[[], Awaitable[Any]]
    ) -> Any:
        # Serving from a trace never awaits; only live paths do. We compute
        # the decision under the lock, then await outside it so one slow
        # tool call doesn't serialize the whole agent at record time...
        # except it must, for deterministic event ordering (v0 contract).
        with self._lock:
            req = to_jsonable(request)
            if self.redact is not None:
                req = self.redact(req)
            fp = fingerprint(kind, name, req)

            if self.mode is Mode.REPLAY and (
                self.live_from is None or self.cursor < self.live_from
            ):
                return self._serve_from_trace(kind, name, req, fp)

            seq = self.cursor
            self.cursor += 1
            live = self.mode is Mode.REPLAY  # live suffix of a fork

        t0 = time.perf_counter()
        try:
            resp = await live_fn()
        except Exception as e:
            self._append(
                Event(
                    seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                    error={"type": type(e).__name__, "message": str(e)},
                    duration_ms=(time.perf_counter() - t0) * 1000, live=live,
                ),
                live,
            )
            raise
        self._append(
            Event(
                seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                response=self._redacted(to_jsonable(resp)),
                duration_ms=(time.perf_counter() - t0) * 1000, live=live,
            ),
            live,
        )
        return resp

    def handle_stream(self, kind: str, name: str, request: Any) -> tuple[str, Any]:
        """Open a streaming call.

        Returns ("replay", recorded_response) when the stream is served from
        the trace, or ("record", StreamRecorder) when the caller should run
        the call live and feed each consumed chunk to the recorder. Unlike
        `handle`, nothing is appended here -- the event lands when the
        recorder is finalized, so only chunks the caller actually pulled
        are recorded.
        """
        with self._lock:
            req = to_jsonable(request)
            if self.redact is not None:
                req = self.redact(req)
            fp = fingerprint(kind, name, req)
            if self.mode is Mode.REPLAY and (
                self.live_from is None or self.cursor < self.live_from
            ):
                return ("replay", self._serve_from_trace(kind, name, req, fp))
            seq = self.cursor
            self.cursor += 1
            rec = StreamRecorder(
                self, seq, kind, name, fp, req, live=self.mode is Mode.REPLAY
            )
            self._pending_streams.add(rec)
            return ("record", rec)

    # -- branches ----------------------------------------------------------

    def _record_call(
        self, kind: str, name: str, req: Any, fp: str, live_fn: Callable[[], Any]
    ) -> Any:
        seq = self.cursor
        self.cursor += 1
        t0 = time.perf_counter()
        try:
            resp = live_fn()
        except Exception as e:
            # The failure itself is part of the run; record it, then let it fly.
            self._append(
                Event(
                    seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                    error={"type": type(e).__name__, "message": str(e)},
                    duration_ms=(time.perf_counter() - t0) * 1000,
                ),
                live=False,
            )
            raise
        self._append(
            Event(
                seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                response=self._redacted(to_jsonable(resp)),
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            live=False,
        )
        return resp

    def _serve_from_trace(self, kind: str, name: str, req: Any, fp: str) -> Any:
        assert self.matcher is not None
        ev = self.matcher.match(self.cursor, kind, name, fp, req, self.trace)
        # Advance past the served event, not just by one: fuzzy matching may
        # skip ahead, and replay never goes backwards. (Recorded seq == index.)
        # max() because the parallel matcher can serve events out of order;
        # the cursor tracks the furthest point of the trace touched so far.
        self.cursor = max(self.cursor, ev.seq + 1)
        if self.on_step is not None:
            self.on_step(ev)
        if self.break_at is not None and ev.seq == self.break_at:
            # The agent is genuinely mid-flight here: its frames, message
            # lists and local state are live on the stack -- but the model
            # behind it is a file, so you can sit at this prompt for an
            # hour at $0 and re-run to this exact point forever.
            breakpoint()
        if ev.error is not None:
            raise ReplayedError(ev.error["type"], ev.error["message"], step=ev.seq)
        return ev.response

    def _live_during_fork(
        self, kind: str, name: str, req: Any, fp: str, live_fn: Callable[[], Any]
    ) -> Any:
        seq = self.cursor
        self.cursor += 1
        t0 = time.perf_counter()
        try:
            resp = live_fn()
        except Exception as e:
            self._append(
                Event(
                    seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                    error={"type": type(e).__name__, "message": str(e)},
                    duration_ms=(time.perf_counter() - t0) * 1000, live=True,
                ),
                live=True,
            )
            raise
        self._append(
            Event(
                seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                response=self._redacted(to_jsonable(resp)),
                duration_ms=(time.perf_counter() - t0) * 1000, live=True,
            ),
            live=True,
        )
        return resp

    # -- helpers -------------------------------------------------------------

    def _redacted(self, value: Any) -> Any:
        return self.redact(value) if self.redact is not None else value

    def _append(self, ev: Event, live: bool) -> None:
        with self._lock:
            if live:
                self.new_events.append(ev)
            else:
                self.trace.events.append(ev)
            if self._file is not None:
                write_event(self._file, ev)


def intercept(kind: str, name: str, request: Any, live_fn: Callable[[], Any]) -> Any:
    """Route a call through the active session, or straight to live code."""
    s = current_session()
    if s is None:
        return live_fn()
    return s.handle(kind, name, request, live_fn)


async def intercept_async(
    kind: str, name: str, request: Any, live_fn: Callable[[], Awaitable[Any]]
) -> Any:
    s = current_session()
    if s is None:
        return await live_fn()
    return await s.handle_async(kind, name, request, live_fn)


def stream_intercept(kind: str, name: str, request: Any) -> tuple[str, Any] | None:
    """Streaming twin of intercept(). None means no session: pass through."""
    s = current_session()
    if s is None:
        return None
    return s.handle_stream(kind, name, request)


# -- public context managers ---------------------------------------------


@contextlib.contextmanager
def record(
    path: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    redact: Redactor | None = None,
) -> Iterator[Session]:
    """Record a live run to `path`. Events are flushed per call (crash-safe)."""
    s = Session(Mode.RECORD, redact=redact, write_path=path)
    if meta:
        s.trace.meta.update(meta)
    s.open_for_write()
    token = _current.set(s)
    try:
        yield s
    finally:
        _current.reset(token)
        s.close()


@contextlib.contextmanager
def replay(
    path: str | Path,
    *,
    match: str = "strict",
    require_full_consumption: bool = False,
    on_step: "Callable[[Event], None] | None" = None,
    break_at: int | None = None,
) -> Iterator[Session]:
    """Replay a recorded run from `path`. Fully offline: no live calls occur.

    `break_at=K` pauses the agent mid-flight at step K in the Python
    debugger; `on_step` is a callback fired for every replayed event.
    """
    trace = Trace.load(path)
    s = Session(
        Mode.REPLAY,
        trace=trace,
        matcher=get_matcher(match),
        on_step=on_step,
        break_at=break_at,
    )
    token = _current.set(s)
    try:
        yield s
    finally:
        _current.reset(token)
        # Stateful matchers (parallel) know exactly which events were served;
        # positional matchers are measured by how far the cursor got.
        consumed_set = getattr(s.matcher, "consumed", None)
        consumed = len(consumed_set) if consumed_set is not None else s.cursor
        if consumed < len(trace.events):
            msg = (
                f"replay consumed {consumed} of {len(trace.events)} recorded events; "
                f"the run ended earlier than the recording"
            )
            if require_full_consumption:
                raise AssertionError(msg)
            warnings.warn(msg, UnconsumedEventsWarning, stacklevel=3)


@contextlib.contextmanager
def fork(
    path: str | Path,
    *,
    at: int,
    match: str = "strict",
    save_as: str | Path | None = None,
) -> Iterator[Session]:
    """Time travel: serve steps [0, at) from the trace, then go live.

    Apply your intervention (patched prompt, fixed tool, new model) in your
    own code before calling the agent -- rewind controls *where* history
    ends and the experiment begins. Live suffix events are available on
    `session.new_events` and, with `save_as`, written to a new trace file
    whose header records the parent trace and fork point (provenance).
    """
    trace = Trace.load(path)
    if not 0 <= at <= len(trace.events):
        raise ValueError(
            f"fork point {at} out of range: trace has {len(trace.events)} events"
        )
    s = Session(
        Mode.REPLAY,
        trace=trace,
        matcher=get_matcher(match),
        live_from=at,
        write_path=save_as,
    )
    if save_as is not None:
        s.trace.meta = dict(trace.meta)
        s.trace.meta["forked_from"] = {"path": str(path), "at": at}
        s.open_for_write()
        # Preserve the shared prefix in the new file so a fork trace is
        # itself replayable from step 0.
        for ev in trace.events[:at]:
            write_event(s._file, ev)  # type: ignore[arg-type]
    token = _current.set(s)
    try:
        yield s
    finally:
        _current.reset(token)
        s.close()
