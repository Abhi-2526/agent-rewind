"""Sessions: the state machine behind record / replay / fork.

Concurrency model: the session-wide re-entrant lock covers only the small
stateful core -- the replay match decision (cursor/consumed bookkeeping),
seq reservation (call-start order), and appending a finished event. Request
canonicalization, fingerprinting, and the user's redactor run BEFORE the
lock; the live call itself (sync `live_fn()` or async `await live_fn()`) and
replay delivery (the `on_step` callback, a `break_at` breakpoint, raising a
replayed error) run AFTER it. Concurrent LLM/tool calls therefore really
overlap at record time, whether they come from asyncio tasks or from raw
threads -- a slow synchronous call bridged onto an event loop
(`asyncio.to_thread`) never stalls the loop by holding the lock across its
duration, and sitting at a `break_at` prompt does not freeze other threads'
calls. Events land on disk in COMPLETION order with call-start seqs --
`Trace.load` re-sorts by seq so replay sees start order. For runs whose
concurrent ordering is nondeterministic, use `match="parallel"`
(identity-based serving).

Context propagation: the current session lives in a contextvars.ContextVar,
so async tasks spawned within a `with rewind.record(...)` block inherit it,
and nothing leaks across unrelated asyncio tasks. Raw OS threads
(threading.Thread, ThreadPoolExecutor) start with an EMPTY context, so a
call made in one is neither recorded nor served unless the caller copies the
context in (contextvars.copy_context().run(fn), or asyncio.to_thread, which
does it for you).

Redaction: the fingerprint that gives a call its replay identity is computed
over the RAW request, before redaction; the redactor is then applied to the
stored request/response (and to recorded error dicts). Scrubbing a payload
therefore never desyncs record-time and replay-time identity.
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
import io
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, cast

from .errors import make_replayed_error
from .matching import Matcher, get_matcher
from .trace import (
    FORMAT_VERSION,
    STREAM_ERROR_KEY,
    STREAM_KEY,
    STREAM_STEP_KEY,
    STREAM_TRUNCATED_KEY,
    Event,
    Normalizer,
    Redactor,
    Trace,
    blob_dir_for,
    copy_event_blobs,
    externalize_blobs,
    fingerprint,
    from_jsonable,
    to_jsonable,
    write_event,
)

_current: contextvars.ContextVar["Session | None"] = contextvars.ContextVar(
    "rewind_session", default=None
)


def current_session() -> "Session | None":
    return _current.get()


class ThreadlessCallWarning(UserWarning):
    """A recorded/replayed call ran in a thread whose context has no session.

    Raw threads (threading.Thread / ThreadPoolExecutor) start with an EMPTY
    contextvars context, so a decorated/patched call made in one is neither
    recorded nor replayed. Propagate the context to capture it.
    """


# How many record/replay/fork sessions are active anywhere in the process, so a
# call that finds NO session in its own context can tell "nothing is recording"
# (stay silent) from "something is recording, but not in this thread" (warn).
_session_activity = threading.Lock()
_active_session_count = 0
_warned_threadless = False


def _session_entered() -> None:
    global _active_session_count, _warned_threadless
    with _session_activity:
        _active_session_count += 1
        _warned_threadless = False  # one warning budget per top-level session


def _session_exited() -> None:
    global _active_session_count
    with _session_activity:
        _active_session_count -= 1


def _warn_if_threadless() -> None:
    global _warned_threadless
    with _session_activity:
        if _warned_threadless or _active_session_count == 0:
            return
        _warned_threadless = True
    warnings.warn(
        "rewind: a decorated/patched call ran with no active session in this "
        "thread's context. Raw threads (threading.Thread / ThreadPoolExecutor) "
        "start with an EMPTY contextvars context, so the call was neither "
        "recorded nor replayed. Propagate the context to capture it: "
        "contextvars.copy_context().run(fn), or asyncio.to_thread(fn).",
        ThreadlessCallWarning,
        stacklevel=4,
    )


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
        self,
        *,
        truncated: bool = False,
        error: BaseException | None = None,
        at_open: bool = False,
    ) -> None:
        """Append the event. Idempotent: the first call wins.

        `at_open` distinguishes the two 0-chunk failure modes, which replay must
        treat differently: True means the create() call itself raised (no stream
        ever opened) -> Event.error, so replay raises at stream-open; False (the
        default, used from stream ITERATION) means the stream opened and then a
        pull raised -> error in the body, so replay opens the stream, re-yields
        the consumed chunks (possibly none), and raises at the same point.
        """
        with self._session._lock:
            if self._done:
                return
            self._done = True
            self._session._pending_streams.discard(self)
        duration = (time.perf_counter() - self._t0) * 1000
        if error is not None and at_open:
            # create() failed before a stream existed: Event.error, so replay
            # raises at stream-open, matching the live failure's timing.
            ev = Event(
                seq=self._seq, kind=self._kind, name=self._name,
                fingerprint=self._fp, request=self._request,
                error=self._session._error_dict(error),
                duration_ms=duration, live=self._live,
            )
        elif error is not None:
            # The stream OPENED, then a pull raised (after 0+ chunks). Keep the
            # chunks the caller actually consumed plus the error in the body (not
            # Event.error), so replay re-yields those chunks and then raises at
            # the same point -- including a failure on the very first pull, where
            # zero chunks were consumed but the stream did open.
            response: dict[str, Any] = {
                STREAM_KEY: self._session._redacted(to_jsonable(self.chunks)),
                STREAM_ERROR_KEY: self._session._error_dict(error),
            }
            ev = Event(
                seq=self._seq, kind=self._kind, name=self._name,
                fingerprint=self._fp, request=self._request,
                response=response, duration_ms=duration, live=self._live,
            )
        else:
            response = {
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
        normalize: Normalizer | None = None,
        live_from: int | None = None,
        write_path: str | Path | None = None,
        on_step: "Callable[[Event], None] | None" = None,
        break_at: int | None = None,
        externalize: int | None = None,
    ) -> None:
        self.mode = mode
        self.trace = trace if trace is not None else Trace()
        self.matcher = matcher
        # A matcher instance may be reused across replay()/fork() sessions (the
        # documented `replay(match=ParallelMatcher())` pattern). Clear any
        # per-session state it carries so each session starts fresh -- otherwise
        # e.g. ParallelMatcher's `consumed` set leaks and an identical re-replay
        # spuriously diverges. Stateless matchers expose no reset() and are
        # skipped.
        if matcher is not None:
            reset = getattr(matcher, "reset", None)
            if callable(reset):
                reset()
        self.redact = redact
        self.normalize = normalize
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
        # Events actually SERVED from the trace this session. Distinct from
        # `cursor`: fuzzy matching can skip past events (cursor jumps) without
        # serving them, and the parallel matcher serves out of order. This is
        # the honest measure behind require_full_consumption.
        self._served = 0
        # Live-suffix events (a fork going live past the boundary) get seqs from
        # a DEDICATED counter starting at the fork boundary -- not from `cursor`.
        # `cursor` tracks how far the prefix has been consumed, which for a
        # non-positional (parallel/fuzzy) matcher can still lag the boundary
        # when a live call fires; minting the live seq from `cursor` would then
        # collide with an as-yet-unconsumed prefix event (corrupting a save_as
        # trace with duplicate/holed seqs). Starting at `live_from` keeps the
        # live suffix strictly after the prefix and the saved trace contiguous.
        self._live_seq = live_from if live_from is not None else 0
        # Events produced live during a fork's suffix, kept separately so the
        # user can inspect "what happened after my intervention".
        self.new_events: list[Event] = []
        # Streams currently being recorded; finalized on session close if
        # the caller abandoned them without exhausting or closing.
        self._pending_streams: set[StreamRecorder] = set()
        self._lock = threading.RLock()
        self._file: io.TextIOBase | None = None
        self._write_path = Path(write_path) if write_path else None
        # Blob externalization (format v2): payloads >= this many bytes are
        # stored content-addressed next to the WRITTEN file. Read-side blobs
        # (serving a v2 trace) resolve via self.trace.blob_dir instead.
        self._externalize = externalize
        self._blob_write_dir = (
            blob_dir_for(self._write_path)
            if externalize is not None and self._write_path is not None
            else None
        )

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
        # _prepare (canonicalization, fingerprint, the user's redactor) reads
        # only immutable session config, so it runs BEFORE the lock: concurrent
        # calls never serialize on payload size or a slow redactor. Under the
        # lock: the replay match decision and seq reservation. After it: the
        # live call (so a slow synchronous call bridged onto an event loop via
        # asyncio.to_thread never stalls the loop) or, when serving, delivery
        # (on_step / break_at / raising -- user code stays outside the lock).
        # Events still carry call-start seqs and are re-sorted by seq on load.
        req, fp = self._prepare(kind, name, request)
        serve: Event | None = None
        with self._lock:
            if self.mode is Mode.REPLAY:
                go_live, ev = self._replay_or_live(kind, name, req, fp)
                if not go_live:
                    assert ev is not None
                    self._consume(ev)
                    serve = ev
            if serve is None:
                seq, live = self._reserve_seq()
        if serve is not None:
            return self._deliver(serve)

        t0 = time.perf_counter()
        try:
            resp = live_fn()
        except BaseException as e:
            # BaseException so an interrupted call (e.g. KeyboardInterrupt)
            # still records its reserved seq instead of leaving a hole.
            self._append(
                Event(
                    seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                    error=self._error_dict(e),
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

    async def handle_async(
        self, kind: str, name: str, request: Any, live_fn: Callable[[], Awaitable[Any]]
    ) -> Any:
        # Mirror handle(): prepare before the lock, decide + reserve under it,
        # await the live call (or deliver a served event) after it. Serving
        # from a trace never awaits; only live paths do.
        req, fp = self._prepare(kind, name, request)
        serve: Event | None = None
        with self._lock:
            if self.mode is Mode.REPLAY:
                go_live, ev = self._replay_or_live(kind, name, req, fp)
                if not go_live:
                    assert ev is not None
                    self._consume(ev)
                    serve = ev
            if serve is None:
                seq, live = self._reserve_seq()
        if serve is not None:
            return self._deliver(serve)

        t0 = time.perf_counter()
        try:
            resp = await live_fn()
        except BaseException as e:
            # BaseException, not Exception: asyncio.CancelledError (a timed-out
            # or hedged call) must still record its reserved seq, or the trace
            # gets a hole that desyncs positional replay.
            self._append(
                Event(
                    seq=seq, kind=kind, name=name, fingerprint=fp, request=req,
                    error=self._error_dict(e),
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
        req, fp = self._prepare(kind, name, request)
        serve: Event | None = None
        with self._lock:
            if self.mode is Mode.REPLAY:
                go_live, ev = self._replay_or_live(kind, name, req, fp)
                if not go_live:
                    assert ev is not None
                    self._consume(ev)
                    serve = ev
            if serve is None:
                seq, live = self._reserve_seq()
                rec = StreamRecorder(self, seq, kind, name, fp, req, live=live)
                self._pending_streams.add(rec)
                return ("record", rec)
        payload = self._deliver(serve)
        if isinstance(payload, dict) and STREAM_KEY in payload:
            # Tag the served payload (a fresh from_jsonable copy, never the
            # trace's own dict) with the event's seq so a replayed mid-stream
            # error can carry the real step.
            payload = {**payload, STREAM_STEP_KEY: serve.seq}
        return ("replay", payload)

    # -- branches ----------------------------------------------------------

    def _fork_prefix_event(self, kind: str, name: str, req: Any, fp: str) -> "Event | None":
        """During a fork with a non-positional matcher, find the recorded event
        (within the [0, live_from) prefix) that should serve this call, or None
        to go live. Positional matchers keep their cursor-based gate instead --
        this exists because identity/similarity matching has no cursor position
        to compare against the fork boundary, so it would otherwise serve or
        crash on post-boundary events (see fork tests)."""
        assert self.matcher is not None and self.live_from is not None
        serve_prefix = getattr(self.matcher, "serve_prefix", None)
        assert serve_prefix is not None  # only called for non-positional matchers
        return serve_prefix(  # type: ignore[no-any-return]
            self.cursor, kind, name, fp, req, self.trace, self.live_from
        )

    def _consume(self, ev: Event) -> None:
        """Bookkeeping for a served event -- must run under the lock.

        Advance past the served event, not just by one: fuzzy matching may
        skip ahead, and replay never goes backwards. (Recorded seq == index.)
        max() because the parallel matcher can serve events out of order;
        the cursor tracks the furthest point of the trace touched so far.
        `_served` counts events actually delivered -- fuzzy skips move the
        cursor but not this count."""
        self.cursor = max(self.cursor, ev.seq + 1)
        self._served += 1

    def _deliver(self, ev: Event) -> Any:
        """Hand a consumed event to the agent -- runs OUTSIDE the lock, so the
        user's on_step callback, a break_at debugger pause, and the raise of a
        replayed error never block other threads' calls."""
        if self.on_step is not None:
            self.on_step(ev)
        if self.break_at is not None and ev.seq == self.break_at:
            # The agent is genuinely mid-flight here: its frames, message
            # lists and local state are live on the stack -- but the model
            # behind it is a file, so you can sit at this prompt for an
            # hour at $0 and re-run to this exact point forever.
            breakpoint()
        if ev.error is not None:
            # make_replayed_error tolerates redactor-reshaped / old-and-partial
            # error dicts (falls back to a plain ReplayedError), and when the
            # original class resolves, raises an instance catchable AS that class
            # so recorded error-recovery paths reproduce on replay.
            raise make_replayed_error(ev.error, ev.seq)
        # Revive lossless markers (bytes, externalized blobs) so the agent gets
        # back the same value it recorded, not the on-disk marker dict.
        return from_jsonable(ev.response, blobs=self.trace.blob_resolver())

    def _replay_or_live(self, kind: str, name: str, req: Any, fp: str) -> "tuple[bool, Event | None]":
        """REPLAY-mode decision, under lock. Returns (go_live, event):
        go_live True means run the call live (fork suffix); otherwise `event`
        is the recorded event to serve. Genuine divergence still raises."""
        assert self.matcher is not None
        if self.live_from is None:
            # Pure replay: always serve; the matcher raises on real divergence.
            return (False, self.matcher.match(self.cursor, kind, name, fp, req, self.trace))
        if getattr(self.matcher, "positional", True):
            # Positional fork: the cursor reaching the boundary is "go live".
            if self.cursor >= self.live_from:
                return (True, None)
            return (False, self.matcher.match(self.cursor, kind, name, fp, req, self.trace))
        # Non-positional fork: serve from the prefix, else go live.
        ev = self._fork_prefix_event(kind, name, req, fp)
        return (ev is None, ev)

    # -- helpers -------------------------------------------------------------

    def _reserve_seq(self) -> tuple[int, bool]:
        """Reserve the seq for a call about to run live, and whether it is a
        fork's live suffix. Must be called under the lock. RECORD events use
        `cursor`; fork live-suffix events (mode REPLAY going live) use the
        dedicated `_live_seq` so they can't collide with an unconsumed prefix
        event (see `_live_seq` in __init__)."""
        if self.mode is Mode.REPLAY:  # fork suffix: past the boundary, live
            seq = self._live_seq
            self._live_seq += 1
            return seq, True
        seq = self.cursor
        self.cursor += 1
        return seq, False

    def _prepare(self, kind: str, name: str, request: Any) -> tuple[Any, str]:
        """Canonicalize a request and compute its (kind, name, request) identity.

        The fingerprint is taken over the raw request AFTER an optional
        `normalize` pass, then redaction is applied to the stored copy. Two
        distinct hooks, deliberately:

        * `normalize` changes IDENTITY (drops volatile fields like a timestamp
          from the fingerprint) and so must run identically at record and
          replay. The stored request keeps its real, un-normalized value.
        * `redact` is cosmetic and record-only: it scrubs the STORED payload but
          never the fingerprint, so scrubbing can't desync record/replay
          identities under strict/parallel matching.
        """
        raw = to_jsonable(request)
        fp = fingerprint(kind, name, self._normalized(raw))
        req = self._redacted(raw)
        return req, fp

    def _normalized(self, raw: Any) -> Any:
        """Apply the identity normalizer (if any) and re-canonicalize its output
        so the fingerprint stays process-stable, exactly like a raw request."""
        if self.normalize is None:
            return raw
        return to_jsonable(self.normalize(raw), _escape=False)

    def _redacted(self, value: Any) -> Any:
        # The redactor is user code returning ANYTHING; re-canonicalize its
        # output so a non-JSON-native value it returns (bytes it wants to keep, a
        # pydantic model, a set) still goes through to_jsonable's fidelity ladder
        # and record-time warning, instead of being silently repr'd by json's
        # default= and served as a bare string on replay.
        #
        # `value` was already canonicalized (and marker-escaped) by the caller's
        # first to_jsonable pass, so this second pass uses _escape=False: it must
        # canonicalize any NEW raw values the redactor introduced, but must NOT
        # re-escape the bytes/escape markers the first pass already produced
        # (to_jsonable is not idempotent on its own markers -- double-escaping
        # them would make a bytes response replay as a marker dict).
        #
        # KNOWN LIMITATION: because the redactor runs BETWEEN the two passes, a
        # genuine pass-1 bytes marker and a fresh marker-shaped dict the redactor
        # RETURNS are byte-identical here, so _escape=False leaves the latter
        # un-escaped and it revives to bytes on replay. Only triggers if a
        # redactor emits a single-key dict keyed by an internal sentinel
        # (__bytes_utf8__/__bytes_hex__/__rewind_literal__) -- see README. The
        # jsonable-first design is deliberate: the redactor sees a uniform
        # dict/list view so it can scrub secrets inside pydantic models / objects
        # that a raw-value redactor would be blind to.
        if self.redact is None:
            return value
        return to_jsonable(self.redact(value), _escape=False)

    def _error_dict(self, e: BaseException) -> dict[str, Any]:
        """Build (and redact) the error record for a failed call.

        Beyond {type, message}, we store the class's module + qualname and a few
        commonly-inspected scalar attributes so replay can raise an exception
        catchable AS the original class (see errors.make_replayed_error) --
        letting an agent's `except ProviderError: retry()` recovery reproduce.
        The redactor also sees this dict, so secrets in the message or attrs can
        be scrubbed before they reach disk."""
        cls = type(e)
        err: dict[str, Any] = {
            "type": cls.__name__,
            "message": str(e),
            "module": cls.__module__,
            "qualname": cls.__qualname__,
        }
        # Reconstructable scalars that recovery code commonly reads (e.g.
        # e.status_code == 429). Only JSON-safe values; live objects like
        # httpx response/request are intentionally omitted.
        attrs: dict[str, Any] = {}
        for name in ("status_code", "code", "param", "request_id", "retry_after"):
            if hasattr(e, name):
                v = getattr(e, name)
                if v is None or isinstance(v, (bool, int, float, str)):
                    attrs[name] = v
        body = getattr(e, "body", None)
        if body is None or isinstance(body, (dict, list, str, bool, int, float)):
            if hasattr(e, "body"):
                attrs["body"] = body
        # A provider error usually wraps the live httpx response. The OBJECT
        # can't be recorded, but the two things recovery code actually reads
        # off it -- status_code and headers (retry-after backoff logic) -- are
        # scalars. make_replayed_error serves them back on a synthetic
        # `.response` shim; like everything here, they pass through the
        # redactor before touching disk (headers can carry secrets).
        resp = getattr(e, "response", None)
        if resp is not None:
            rinfo: dict[str, Any] = {}
            sc = getattr(resp, "status_code", None)
            if isinstance(sc, int) and not isinstance(sc, bool):
                rinfo["status_code"] = sc
            headers = getattr(resp, "headers", None)
            if headers is not None:
                try:
                    rinfo["headers"] = {
                        str(k): str(v) for k, v in dict(headers).items()
                    }
                except Exception:
                    pass  # exotic headers object; skip rather than crash a record
            if rinfo:
                attrs["response"] = rinfo
        if attrs:
            err["attrs"] = attrs
        # redaction may transform the dict; make_replayed_error degrades
        # gracefully if it drops the module/qualname/attrs keys.
        return cast("dict[str, Any]", self._redacted(err))

    def _append(self, ev: Event, live: bool) -> None:
        with self._lock:
            if self._externalize is not None and self._blob_write_dir is not None:
                # AFTER fingerprint (identity is over the full content) and
                # AFTER redaction (the redactor saw the real payload): large
                # leaves leave the event line for the content-addressed blob
                # dir. Blobs are written before the event line, so a flushed
                # line's blobs always exist on disk (crash ordering).
                ev.request = externalize_blobs(
                    ev.request, self._blob_write_dir, self._externalize
                )
                if ev.response is not None:
                    ev.response = externalize_blobs(
                        ev.response, self._blob_write_dir, self._externalize
                    )
            if live:
                self.new_events.append(ev)
            else:
                self.trace.events.append(ev)
            if self._file is not None:
                write_event(self._file, ev)


# Depth of provider-SDK interception on the current call stack (context-local).
# When one patched provider call runs live and internally invokes ANOTHER
# patched provider (litellm.completion -> the OpenAI SDK it wraps, say), the
# inner call is the SAME logical operation, not a second one: recording it too
# would double-count tokens/cost and orphan an event on replay. Provider
# wrappers pass provider=True so a nested provider call passes straight to live
# code instead of recording. Decorator interception (@rewind.llm/tool/memory)
# leaves provider=False, so genuinely nested user ops (a tool that calls an llm)
# still both record.
_provider_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "rewind_provider_depth", default=0
)


def intercept(
    kind: str, name: str, request: Any, live_fn: Callable[[], Any], *, provider: bool = False
) -> Any:
    """Route a call through the active session, or straight to live code."""
    s = current_session()
    if s is None:
        _warn_if_threadless()
        return live_fn()
    if not provider:
        return s.handle(kind, name, request, live_fn)
    if _provider_depth.get() > 0:  # nested provider call: already captured above
        return live_fn()
    token = _provider_depth.set(1)
    try:
        return s.handle(kind, name, request, live_fn)
    finally:
        _provider_depth.reset(token)


async def intercept_async(
    kind: str,
    name: str,
    request: Any,
    live_fn: Callable[[], Awaitable[Any]],
    *,
    provider: bool = False,
) -> Any:
    s = current_session()
    if s is None:
        _warn_if_threadless()
        return await live_fn()
    if not provider:
        return await s.handle_async(kind, name, request, live_fn)
    if _provider_depth.get() > 0:  # nested provider call: already captured above
        return await live_fn()
    token = _provider_depth.set(1)
    try:
        return await s.handle_async(kind, name, request, live_fn)
    finally:
        _provider_depth.reset(token)


def stream_intercept(kind: str, name: str, request: Any) -> tuple[str, Any] | None:
    """Streaming twin of intercept(). None means pass through: either no
    session is active, or this is a NESTED provider stream (litellm streaming
    through the openai SDK, say) already being recorded by the outer wrapper --
    every stream_intercept caller is a provider surface, so the re-entrancy
    guard applies unconditionally. The outer wrapper sets the depth around its
    live stream-open call (see the surface factory), since stream recording is
    lazy and never passes through intercept()."""
    s = current_session()
    if s is None:
        _warn_if_threadless()
        return None
    if _provider_depth.get() > 0:  # nested provider stream: already captured above
        return None
    return s.handle_stream(kind, name, request)


# -- public context managers ---------------------------------------------


@contextlib.contextmanager
def record(
    path: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    redact: Redactor | None = None,
    normalize: Normalizer | None = None,
    externalize: int | None = None,
) -> Iterator[Session]:
    """Record a live run to `path`. Events are flushed per call (crash-safe).

    `normalize` drops volatile fields from each call's replay identity (pass the
    SAME function to `replay`/`fork`); `redact` scrubs stored payloads.
    `externalize` (a byte threshold, e.g. 64_000) stores payload leaves at or
    above it as content-addressed files under `<path>.blobs/` instead of inline
    -- a repeated image is stored once -- and marks the trace format v2. Replay
    identity is unaffected (fingerprints are computed over the full content);
    the trace file must travel WITH its `.blobs/` directory.
    """
    if externalize is not None and externalize <= 0:
        raise ValueError(f"externalize must be a positive byte threshold, got {externalize}")
    s = Session(
        Mode.RECORD, redact=redact, normalize=normalize, write_path=path,
        externalize=externalize,
    )
    if externalize is not None:
        # v2 is claimed only when the feature is on: plain recordings stay v1
        # and remain readable by older rewinds.
        s.trace.version = FORMAT_VERSION
        s.trace.blobs_threshold = externalize
        s.trace.blob_dir = blob_dir_for(path)
    if meta:
        s.trace.meta.update(meta)
    s.open_for_write()
    token = _current.set(s)
    # Reset provider-call depth for the NEW session: if this session is opened
    # while an outer patched-provider call is live (depth>0), its own provider
    # calls must still be intercepted, not mistaken for already-captured nested
    # ones. Restored on exit so the outer call's guard is unaffected.
    _depth_token = _provider_depth.set(0)
    _session_entered()
    try:
        yield s
    finally:
        _provider_depth.reset(_depth_token)
        _current.reset(token)
        _session_exited()
        s.close()


@contextlib.contextmanager
def replay(
    path: str | Path,
    *,
    match: str | Matcher = "strict",
    require_full_consumption: bool = False,
    on_step: "Callable[[Event], None] | None" = None,
    break_at: int | None = None,
    redact: Redactor | None = None,
    normalize: Normalizer | None = None,
) -> Iterator[Session]:
    """Replay a recorded run from `path`. Fully offline: no live calls occur.

    `break_at=K` pauses the agent mid-flight at step K in the Python
    debugger; `on_step` is a callback fired for every replayed event. `normalize`
    must be the SAME function passed to `record`, so volatile fields are dropped
    from the incoming call's identity the same way they were at record time --
    otherwise a normalized trace won't match. `redact` is accepted for symmetry
    with `record`/`fork` (pure replay records nothing, so it is only meaningful
    when the replay produces live events).
    """
    # Lazy open: matching runs on the event skeleton; only served events'
    # bodies are read back, so replay memory is O(events), not O(bytes).
    trace = Trace.open(path)
    if break_at is not None and not 0 <= break_at < len(trace.events):
        raise ValueError(
            f"break_at={break_at} out of range: trace has {len(trace.events)} "
            f"events (valid steps 0..{len(trace.events) - 1})"
        )
    s = Session(
        Mode.REPLAY,
        trace=trace,
        matcher=get_matcher(match),
        on_step=on_step,
        break_at=break_at,
        redact=redact,
        normalize=normalize,
    )
    token = _current.set(s)
    # Reset provider-call depth for the NEW session: if this session is opened
    # while an outer patched-provider call is live (depth>0), its own provider
    # calls must still be intercepted, not mistaken for already-captured nested
    # ones. Restored on exit so the outer call's guard is unaffected.
    _depth_token = _provider_depth.set(0)
    _session_entered()
    body_failed = False
    try:
        yield s
    except BaseException:
        # The run ended early because it raised (most often a DivergenceError,
        # which is the product). Let that exception propagate untouched --
        # don't let the consumption check below mask it.
        body_failed = True
        raise
    finally:
        _provider_depth.reset(_depth_token)
        _current.reset(token)
        _session_exited()
        # Count events actually SERVED, not cursor progress: fuzzy matching can
        # skip past events without serving them, and "the whole trace replayed"
        # must mean every event was delivered to the agent.
        if not body_failed and s._served < len(trace.events):
            msg = (
                f"replay served {s._served} of {len(trace.events)} recorded "
                f"events; the rest were never served (the run ended earlier "
                f"than the recording, or fuzzy matching skipped past them)"
            )
            if require_full_consumption:
                raise AssertionError(msg)
            warnings.warn(msg, UnconsumedEventsWarning, stacklevel=3)


@contextlib.contextmanager
def fork(
    path: str | Path,
    *,
    at: int,
    match: str | Matcher = "strict",
    save_as: str | Path | None = None,
    redact: Redactor | None = None,
    normalize: Normalizer | None = None,
) -> Iterator[Session]:
    """Time travel: serve steps [0, at) from the trace, then go live.

    Apply your intervention (patched prompt, fixed tool, new model) in your
    own code before calling the agent -- rewind controls *where* history
    ends and the experiment begins. Live suffix events are available on
    `session.new_events` and, with `save_as`, written to a new trace file
    whose header records the parent trace and fork point (provenance). Pass
    `redact` to scrub those live-suffix events before they touch disk, matching
    `record`'s guarantee (the shared prefix is copied verbatim from `path`).
    """
    trace = Trace.open(path)
    if not 0 <= at <= len(trace.events):
        raise ValueError(
            f"fork point {at} out of range: trace has {len(trace.events)} events"
        )
    matcher = get_matcher(match)
    if not getattr(matcher, "positional", True) and not callable(
        getattr(matcher, "serve_prefix", None)
    ):
        # Fail at fork() entry with the contract, not mid-run with an assert:
        # a non-positional matcher has no cursor to compare against the fork
        # boundary, so fork needs its serve_prefix() to bound prefix serving.
        raise TypeError(
            f"fork() with a non-positional matcher requires a serve_prefix() "
            f"method: {type(matcher).__name__} sets positional=False but does "
            f"not define one. Implement serve_prefix(cursor, kind, name, fp, "
            f"request, trace, limit) returning the recorded Event to serve or "
            f"None to go live (see FuzzyMatcher/ParallelMatcher), or use a "
            f"positional matcher."
        )
    s = Session(
        Mode.REPLAY,
        trace=trace,
        matcher=matcher,
        live_from=at,
        write_path=save_as,
        redact=redact,
        normalize=normalize,
        # A fork of a v2 (externalized) trace keeps externalizing its live
        # suffix at the parent's threshold, into the NEW file's blob dir.
        externalize=trace.blobs_threshold if save_as is not None else None,
    )
    if save_as is not None:
        s.trace.meta = dict(trace.meta)
        s.trace.meta["forked_from"] = {"path": str(path), "at": at}
        s.open_for_write()
        # Preserve the shared prefix in the new file so a fork trace is
        # itself replayable from step 0 -- one event at a time (a lazy parent
        # hydrates each line and lets it go; a huge prefix never sits in RAM),
        # and with the blobs the prefix references copied alongside (a fork
        # trace must be self-contained next to its own file).
        assert s._file is not None  # open_for_write() ran: save_as is set
        dest_blob_dir = blob_dir_for(save_as) if trace.blob_dir is not None else None
        for i in range(at):
            ev = trace.events[i]
            write_event(s._file, ev)
            if dest_blob_dir is not None and trace.blob_dir is not None:
                copy_event_blobs(ev, trace.blob_dir, dest_blob_dir)
    token = _current.set(s)
    # Reset provider-call depth for the NEW session: if this session is opened
    # while an outer patched-provider call is live (depth>0), its own provider
    # calls must still be intercepted, not mistaken for already-captured nested
    # ones. Restored on exit so the outer call's guard is unaffected.
    _depth_token = _provider_depth.set(0)
    _session_entered()
    try:
        yield s
    finally:
        _provider_depth.reset(_depth_token)
        _current.reset(token)
        _session_exited()
        s.close()
