"""Trace diffing: where did two runs diverge, and how?

The debugging question this answers: "I changed my prompt/model/tool --
which step changed the run's behavior, and what happened downstream?"

Design notes:

* Alignment identity includes the RESPONSE, not just the request.
  Two runs that asked the same question but got different answers HAVE
  diverged -- that is usually the interesting step (the model responded
  differently), and every downstream request inherits from it.
* Alignment is difflib.SequenceMatcher (LCS-style) over event identities,
  so shared prefixes/suffixes and insertions/deletions are found without
  quadratic hand-rolled code. Within a "replace" block, events are paired
  positionally and scored with the pluggable similarity backend to
  distinguish "changed" from "inserted/deleted".
* The first non-equal entry is the divergence point. Everything before it
  is context; everything after it is consequence.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .similarity import canonicalize, similarity
from .trace import Event, Trace, resolve_blobs


def event_identity(ev: Event, resolve: "Any | None" = None) -> str:
    """What makes two events 'the same step': call identity plus outcome.

    `resolve` is the owning trace's blob resolver (`Trace.blob_resolver()`).
    Without it, an event from a v2 (externalized) trace hashes its blob MARKER
    while the same event recorded inline hashes the content, so two recordings
    of one run would never align -- a false divergence on every large payload.
    """
    outcome = ev.error if ev.error is not None else ev.response
    canonical = json.dumps(
        {"fp": ev.fingerprint, "outcome": resolve_blobs(outcome, resolve)},
        sort_keys=True, default=repr,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class DiffEntry:
    op: str  # "equal" | "changed" | "deleted" | "inserted"
    a: Event | None = None
    b: Event | None = None
    similarity: float | None = None  # for "changed"

    @property
    def step(self) -> int:
        """Position in whichever run has this entry (b wins for inserts)."""
        if self.b is not None:
            return self.b.seq
        assert self.a is not None
        return self.a.seq


@dataclass
class TraceDiff:
    a_path: str
    b_path: str
    entries: list[DiffEntry] = field(default_factory=list)

    def __iter__(self) -> Iterator[DiffEntry]:
        return iter(self.entries)

    @property
    def diverged(self) -> bool:
        return any(e.op != "equal" for e in self.entries)

    @property
    def first_divergence(self) -> DiffEntry | None:
        return next((e for e in self.entries if e.op != "equal"), None)

    def summary(self) -> dict[str, int]:
        out = {"equal": 0, "changed": 0, "deleted": 0, "inserted": 0}
        for e in self.entries:
            out[e.op] += 1
        return out


def diff_traces(
    a: Trace | str | Path, b: Trace | str | Path, *, a_path: str = "a", b_path: str = "b"
) -> TraceDiff:
    if not isinstance(a, Trace):
        a_path = str(a)
        a = Trace.open(a)
    if not isinstance(b, Trace):
        b_path = str(b)
        b = Trace.open(b)

    # Each trace resolves its OWN blobs, so an externalized recording and a
    # plain recording of the same run compare as equal.
    res_a, res_b = a.blob_resolver(), b.blob_resolver()
    ids_a = [event_identity(e, res_a) for e in a.events]
    ids_b = [event_identity(e, res_b) for e in b.events]
    sm = difflib.SequenceMatcher(None, ids_a, ids_b, autojunk=False)

    diff = TraceDiff(a_path=a_path, b_path=b_path)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for ai, bi in zip(range(i1, i2), range(j1, j2)):
                diff.entries.append(DiffEntry("equal", a.events[ai], b.events[bi]))
        elif tag == "delete":
            for ai in range(i1, i2):
                diff.entries.append(DiffEntry("deleted", a.events[ai], None))
        elif tag == "insert":
            for bi in range(j1, j2):
                diff.entries.append(DiffEntry("inserted", None, b.events[bi]))
        else:  # replace: pair positionally, score with similarity
            span_a = list(range(i1, i2))
            span_b = list(range(j1, j2))
            for ai, bi in zip(span_a, span_b):
                ev_a, ev_b = a.events[ai], b.events[bi]
                sim = 0.5 * similarity(
                    resolve_blobs(ev_a.request, res_a),
                    resolve_blobs(ev_b.request, res_b),
                ) + 0.5 * similarity(
                    resolve_blobs(
                        ev_a.response if ev_a.error is None else ev_a.error, res_a
                    ),
                    resolve_blobs(
                        ev_b.response if ev_b.error is None else ev_b.error, res_b
                    ),
                )
                diff.entries.append(DiffEntry("changed", ev_a, ev_b, similarity=sim))
            for ai in span_a[len(span_b):]:
                diff.entries.append(DiffEntry("deleted", a.events[ai], None))
            for bi in span_b[len(span_a):]:
                diff.entries.append(DiffEntry("inserted", None, b.events[bi]))
    return diff


# -- rendering -------------------------------------------------------------


def _short(value: Any, width: int = 70) -> str:
    s = canonicalize(value).replace("\n", "\\n")
    return s if len(s) <= width else s[: width - 3] + "..."


def render_text(diff: TraceDiff, *, context: int = 1, verbose: bool = False) -> str:
    """Human-readable diff report; divergence point first, then the tape."""
    lines: list[str] = []
    s = diff.summary()
    lines.append(f"diff {diff.a_path} -> {diff.b_path}")
    lines.append(
        f"  {s['equal']} equal, {s['changed']} changed, "
        f"{s['deleted']} deleted, {s['inserted']} inserted"
    )
    fd = diff.first_divergence
    if fd is None:
        lines.append("  runs are identical")
        return "\n".join(lines)

    lines.append(f"  first divergence at step {fd.step} ({fd.op})")
    lines.append("")

    interesting: set[int] = set()
    for i, e in enumerate(diff.entries):
        if e.op != "equal":
            lo = max(0, i - context)
            hi = min(len(diff.entries), i + context + 1)
            interesting.update(range(lo, hi))
    last_printed = -1
    for i, e in enumerate(diff.entries):
        if i not in interesting and not verbose:
            continue
        if last_printed != -1 and i > last_printed + 1:
            lines.append("  ...")
        last_printed = i
        mark = {"equal": " ", "changed": "~", "deleted": "-", "inserted": "+"}[e.op]
        ev = e.b or e.a
        assert ev is not None
        sim = f" (sim={e.similarity:.2f})" if e.similarity is not None else ""
        lines.append(f"{mark} [{e.step:>3}] {ev.kind:<4} {ev.name}{sim}")
        if e.op == "changed":
            assert e.a is not None and e.b is not None
            if e.a.fingerprint != e.b.fingerprint:
                lines.append(f"    req  a: {_short(e.a.request)}")
                lines.append(f"    req  b: {_short(e.b.request)}")
            lines.append(f"    resp a: {_short(e.a.error if e.a.error is not None else e.a.response)}")
            lines.append(f"    resp b: {_short(e.b.error if e.b.error is not None else e.b.response)}")
        elif e.op in ("deleted", "inserted") or verbose:
            lines.append(f"    req:  {_short(ev.request)}")
            lines.append(f"    resp: {_short(ev.error if ev.error is not None else ev.response)}")
    return "\n".join(lines)
