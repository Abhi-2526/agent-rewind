"""Matching strategies: how an incoming call is matched to a recorded event.

This is the heart of replay and deliberately pluggable. The three-tier
design (strict / ordered / fuzzy) exists because "did my change alter
behavior?" and "let me poke around this old trace" need different
tolerance:

* strict  -- CI mode. The incoming call must be byte-identical (by
             fingerprint) to the recorded one at this position. Any
             drift is a DivergenceError. Use for regression tests.
* ordered -- debugging mode. Serve by position; if the payload drifted,
             warn but keep going. Kind/name mismatch is still an error
             (serving a tool result to an LLM call helps nobody).
* fuzzy   -- refactor mode. Within a look-ahead window of unconsumed
             events, serve the most similar recorded call above a
             threshold; skipped and drifted matches produce warnings.
             Similarity is pluggable (lexical by default, embeddings
             via rewind.set_similarity).
* parallel -- concurrency mode. Serve by request IDENTITY (exact
             fingerprint), not position: concurrent tool calls complete
             in a different order every run, so each call is matched to
             *its* recorded event regardless of arrival order. Identical
             duplicate requests are served FIFO by recorded seq, which
             keeps replay deterministic even then.
"""

from __future__ import annotations

import warnings
from typing import Any, Protocol

from .errors import DivergenceError
from .similarity import similarity
from .trace import Event, Trace, resolve_blobs


class Matcher(Protocol):
    def match(
        self, cursor: int, kind: str, name: str, fp: str, request: Any, trace: Trace
    ) -> Event: ...


class ReplayDriftWarning(UserWarning):
    """Ordered replay served a response for a request that drifted from the recording."""


def _expect_event(cursor: int, kind: str, name: str, request: Any, trace: Trace) -> Event:
    """Shared guard: there must be a next event and its kind/name must line up."""
    if cursor >= len(trace.events):
        raise DivergenceError(
            step=cursor,
            reason=(
                f"the agent made call #{cursor} ({kind} '{name}') but the trace "
                f"only has {len(trace.events)} events -- the run got longer than "
                f"the recording"
            ),
            expected=None,
            got={"kind": kind, "name": name, "request": request},
        )
    ev = trace.events[cursor]
    if ev.kind != kind or ev.name != name:
        raise DivergenceError(
            step=cursor,
            reason=(
                f"expected {ev.kind} '{ev.name}' at this step, but the agent "
                f"called {kind} '{name}' -- the control flow changed"
            ),
            expected=ev.summary(),
            got={"kind": kind, "name": name, "request": request},
        )
    return ev


class StrictMatcher:
    """Fingerprint-exact positional matching. The CI-grade guarantee."""

    positional = True

    def match(
        self, cursor: int, kind: str, name: str, fp: str, request: Any, trace: Trace
    ) -> Event:
        ev = _expect_event(cursor, kind, name, request, trace)
        if ev.fingerprint != fp:
            raise DivergenceError(
                step=cursor,
                reason=f"request payload for {kind} '{name}' differs from the recording",
                expected=ev.summary(),
                got={"kind": kind, "name": name, "request": request},
            )
        return ev


class OrderedMatcher:
    """Positional matching that tolerates payload drift (with a warning)."""

    positional = True

    def match(
        self, cursor: int, kind: str, name: str, fp: str, request: Any, trace: Trace
    ) -> Event:
        ev = _expect_event(cursor, kind, name, request, trace)
        if ev.fingerprint != fp:
            warnings.warn(
                f"step {cursor}: request for {kind} '{name}' drifted from the "
                f"recording; serving the recorded response anyway (match='ordered').",
                ReplayDriftWarning,
                stacklevel=4,
            )
        return ev


class FuzzyMatchWarning(UserWarning):
    """Fuzzy replay served an approximate or out-of-position match."""


class FuzzyMatcher:
    """Best-similarity matching within a look-ahead window.

    Semantics (deliberate):
    * Only events with the same kind AND name are candidates -- similarity
      never excuses serving a tool result to an LLM call.
    * An exact fingerprint hit anywhere in the window wins immediately.
    * Otherwise the highest-similarity candidate >= threshold is served.
    * Serving an event CONSUMES everything before it in the window (the
      cursor jumps); skipped events are reported via warning. Replay never
      goes backwards -- that would let one recorded response answer two
      different calls, which is a lie.
    """

    positional = False

    def __init__(self, threshold: float = 0.6, window: int = 8) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.window = window

    def serve_prefix(
        self, cursor: int, kind: str, name: str, fp: str, request: Any,
        trace: Trace, limit: int,
    ) -> "Event | None":
        """Fork-bounded serve: match only within the [cursor, limit) prefix
        window; return None (meaning 'go live') when nothing qualifies, rather
        than raising -- past the fork boundary a miss is expected, not drift."""
        window_end = min(cursor + self.window, limit)
        best: Event | None = None
        best_sim = 0.0
        # On a v2 trace the recorded request is a blob MARKER; comparing an
        # incoming payload against a sha scores ~0 and would refuse even a
        # byte-identical request. Put the content back inline first (no-op on v1).
        resolver = trace.blob_resolver()
        for ev in trace.events[cursor:window_end]:
            if ev.kind != kind or ev.name != name:
                continue
            if ev.fingerprint == fp:
                best, best_sim = ev, 1.0
                break
            sim = similarity(resolve_blobs(ev.request, resolver), request)
            if sim > best_sim:
                best, best_sim = ev, sim
        if best is None or best_sim < self.threshold:
            return None
        self._warn_on_serve(cursor, best, best_sim, kind, name)
        return best

    def _warn_on_serve(
        self, cursor: int, best: Event, best_sim: float, kind: str, name: str
    ) -> None:
        if best.seq != cursor:
            warnings.warn(
                f"fuzzy match skipped {best.seq - cursor} recorded event(s) "
                f"(steps {cursor}..{best.seq - 1}) to serve step {best.seq}.",
                FuzzyMatchWarning,
                stacklevel=5,
            )
        elif best_sim < 1.0:
            warnings.warn(
                f"step {best.seq}: served approximate match for {kind} "
                f"'{name}' (similarity={best_sim:.2f}).",
                FuzzyMatchWarning,
                stacklevel=5,
            )

    def match(
        self, cursor: int, kind: str, name: str, fp: str, request: Any, trace: Trace
    ) -> Event:
        if cursor >= len(trace.events):
            # Same guard as positional matchers: the run outgrew the trace.
            _expect_event(cursor, kind, name, request, trace)

        candidates = trace.events[cursor : cursor + self.window]
        best: Event | None = None
        best_sim = 0.0
        # See serve_prefix: a v2 trace stores large requests as blob markers,
        # which must be inlined before any similarity comparison.
        resolver = trace.blob_resolver()
        for ev in candidates:
            if ev.kind != kind or ev.name != name:
                continue
            if ev.fingerprint == fp:
                best, best_sim = ev, 1.0
                break
            sim = similarity(resolve_blobs(ev.request, resolver), request)
            if sim > best_sim:
                best, best_sim = ev, sim

        if best is None or best_sim < self.threshold:
            raise DivergenceError(
                step=cursor,
                reason=(
                    f"no recorded {kind} '{name}' within the next "
                    f"{len(candidates)} events is similar enough "
                    f"(best={best_sim:.2f}, threshold={self.threshold})"
                ),
                expected=trace.events[cursor].summary(),
                got={"kind": kind, "name": name, "request": request},
            )

        if best.seq != cursor:
            warnings.warn(
                f"fuzzy match skipped {best.seq - cursor} recorded event(s) "
                f"(steps {cursor}..{best.seq - 1}) to serve step {best.seq}.",
                FuzzyMatchWarning,
                stacklevel=4,
            )
        elif best_sim < 1.0:
            warnings.warn(
                f"step {best.seq}: served approximate match for {kind} "
                f"'{name}' (similarity={best_sim:.2f}).",
                FuzzyMatchWarning,
                stacklevel=4,
            )
        return best


class ParallelMatcher:
    """Identity-based matching for concurrent calls.

    Completion order of parallel tool calls (asyncio.gather, thread pools)
    is nondeterministic, so positional matching would report divergence on
    a perfectly healthy run. This matcher serves each incoming call the
    unconsumed recorded event with the SAME exact fingerprint (kind + name
    + request), wherever it sits in the trace:

    * order-independent: A,B recorded / B,A replayed both work;
    * exact: payload drift is a DivergenceError, like `strict` -- this is
      still a CI-grade guarantee, just order-free;
    * duplicate-safe: two byte-identical requests consume their recorded
      events FIFO by seq, so replay stays deterministic even then.
    """

    positional = False

    def __init__(self) -> None:
        self.consumed: set[int] = set()

    def reset(self) -> None:
        """Clear per-replay state so a REUSED instance starts each session
        fresh. A matcher instance may be passed to more than one `replay()`
        (the documented `replay(match=ParallelMatcher())` pattern); without this
        the leftover `consumed` set would make an identical re-replay diverge.
        The session calls this at entry; stateless matchers don't need it."""
        self.consumed = set()

    def serve_prefix(
        self, cursor: int, kind: str, name: str, fp: str, request: Any,
        trace: Trace, limit: int,
    ) -> "Event | None":
        """Fork-bounded serve: match by identity only within [0, limit) and
        only among unconsumed events; return None ('go live') on a miss rather
        than raising -- beyond the fork boundary a miss is expected."""
        for i, m in enumerate(trace.metas[:limit]):
            if m.seq in self.consumed:
                continue
            if m.fingerprint == fp:
                self.consumed.add(m.seq)
                return trace.events[i]
        return None

    def match(
        self, cursor: int, kind: str, name: str, fp: str, request: Any, trace: Trace
    ) -> Event:
        # Identity scans run over the METAS (seq/fingerprint skeletons): on a
        # lazily-opened trace this touches no payload bodies -- only the one
        # matched event is hydrated. Scanning trace.events here would re-read
        # the whole file per call (O(N^2) replay) on big traces.
        nearest_i: "int | None" = None
        for i, m in enumerate(trace.metas):
            if m.seq in self.consumed:
                continue
            if m.fingerprint == fp:
                self.consumed.add(m.seq)
                return trace.events[i]
            if nearest_i is None and m.kind == kind and m.name == name:
                nearest_i = i  # best hint for the error message
        raise DivergenceError(
            step=cursor,
            reason=(
                f"no unconsumed recorded event matches this {kind} '{name}' "
                f"by identity (match='parallel' requires an exact request "
                f"match; {len(trace.events) - len(self.consumed)} events remain)"
            ),
            expected=trace.events[nearest_i].summary() if nearest_i is not None else None,
            got={"kind": kind, "name": name, "request": request},
        )


_REGISTRY: dict[str, type] = {
    "strict": StrictMatcher,
    "ordered": OrderedMatcher,
    "fuzzy": FuzzyMatcher,
    "parallel": ParallelMatcher,
}


def get_matcher(match: "str | Matcher") -> Matcher:
    """Resolve a strategy name -- or pass a configured Matcher instance through.

    `replay(path, match=FuzzyMatcher(threshold=0.8, window=16))` is how the
    fuzzy knobs (or a fully custom Matcher) reach a session.
    """
    if not isinstance(match, str):
        if isinstance(match, type):
            raise TypeError(
                f"match must be a Matcher instance, not the class itself; "
                f"did you mean {match.__name__}()?"
            )
        if callable(getattr(match, "match", None)):
            return match
        raise TypeError(
            f"match must be a strategy name or a Matcher instance (an object "
            f"with a .match(...) method); got {type(match).__name__}"
        )
    try:
        return _REGISTRY[match]()  # type: ignore[no-any-return]
    except KeyError:
        raise ValueError(
            f"unknown match strategy {match!r}; available: {sorted(_REGISTRY)}"
        ) from None
