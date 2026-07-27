"""A full-screen curses TUI stepper for `rewind show` — an upgrade to the
line-based `-i` stepper. Stdlib only (`curses`).

Design: every decision (navigation, filtering, layout, formatting) lives in a
PURE function that takes state + input and returns data, so the interesting
logic is fast to unit-test without a terminal. The curses-coupled shell
(`run`/`_main_loop`/`_draw`) is a thin adapter that reads keys and blits
strings. It degrades gracefully: no curses, no TTY, or a bad `$TERM` all fall
back to the line stepper (the caller treats a `None` return as "unsupported"),
so the TUI can never crash a `rewind show`.
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from typing import Any, Sequence

from .cli import _err_field, _fmt_ts, _ms, _preview, render_step
from .trace import Event, Trace, resolve_blobs

try:
    import curses
except ImportError:  # pragma: no cover - platform without curses (e.g. Windows)
    curses = None  # type: ignore[assignment]

# Key codes, defaulting to the standard ncurses values so the pure key handler
# works even when curses isn't importable (tests, Windows).
KEY_DOWN = getattr(curses, "KEY_DOWN", 258)
KEY_UP = getattr(curses, "KEY_UP", 259)
KEY_NPAGE = getattr(curses, "KEY_NPAGE", 338)
KEY_PPAGE = getattr(curses, "KEY_PPAGE", 339)
KEY_RESIZE = getattr(curses, "KEY_RESIZE", 410)
KEY_ENTER = getattr(curses, "KEY_ENTER", 343)
KEY_BACKSPACE = getattr(curses, "KEY_BACKSPACE", 263)
_ESC = 27
_BACKSPACES = (KEY_BACKSPACE, 127, 8)
_ENTERS = (KEY_ENTER, ord("\n"), ord("\r"))


@dataclass
class TuiState:
    # A plain list, or a lazily-hydrating LazyEventList (rewind show on a big
    # trace): the TUI only reads by index, so any Sequence works.
    events: Sequence[Event]
    total: int
    order: list[int]  # indices into events currently visible (post-filter)
    sel: int  # index into order
    top: int  # index into order of the first visible list row
    filter_text: str = ""
    mode: str = "normal"  # "normal" | "filter"
    expanded: bool = False
    body_h: int = 0
    status: str = ""
    prev_order: list[int] = field(default_factory=list)
    prev_filter: str = ""
    # The owning trace's blob resolver, so externalized (v2) payloads render as
    # their real content in the detail pane rather than as sha markers.
    resolve: Any = None


# -- pure logic -------------------------------------------------------------


def visible_order(events: Sequence[Event], filter_text: str) -> list[int]:
    """Indices of events matching a case-insensitive substring over
    seq/kind/name/request-preview. Empty filter -> every index."""
    if not filter_text:
        return list(range(len(events)))
    needle = filter_text.lower()
    out = []
    for i, ev in enumerate(events):
        hay = f"{ev.seq} {ev.kind} {ev.name} {_preview(ev.request)}".lower()
        if needle in hay:
            out.append(i)
    return out


def clamp_scroll(sel: int, top: int, height: int) -> int:
    """New scroll `top` that keeps `sel` on screen, never negative."""
    if height <= 0:
        return 0
    if sel < top:
        return sel
    if sel >= top + height:
        return sel - height + 1
    return max(0, top)


def layout(cols: int) -> tuple[int, int, int]:
    """(list_w, detail_x, detail_w). List pane ~40% of width, clamped to
    [20, 60]; guards tiny/degenerate terminals to non-negative widths."""
    if cols <= 0:
        return (0, 0, 0)
    list_w = max(20, min(60, cols * 40 // 100))
    if list_w >= cols:  # very narrow terminal: give the list what's left
        list_w = max(0, cols - 1)
    detail_x = min(list_w + 1, cols)
    detail_w = max(0, cols - detail_x)
    return (list_w, detail_x, detail_w)


def list_row(ev: Event, seq_w: int, kind_w: int, name_w: int, time_w: int) -> str:
    """One aligned, width-bounded list row for an event."""
    status = f"ERR {_err_field(ev.error, 'type')}" if ev.error else "ok"
    live = "*" if ev.live else " "
    name = ev.name if len(ev.name) <= name_w else ev.name[: name_w - 1] + "…"
    return (f"{ev.seq:>{seq_w}}{live}{ev.kind:<{kind_w}} {name:<{name_w}} "
            f"{_fmt_ts(ev.ts):<{time_w}} {status}")


def wrap_line(s: str, width: int) -> list[str]:
    """Wrap one line to width, hard-breaking whitespace-free blobs (JSON) so
    no returned line exceeds width. Empty string -> [""]."""
    if width <= 0:
        return [s]
    if not s:
        return [""]
    return textwrap.wrap(
        s, width=width, break_long_words=True, break_on_hyphens=False,
        replace_whitespace=False, drop_whitespace=False,
    ) or [""]


def detail_lines(
    ev: Event, total: int, expanded: bool, width: int, resolve: Any = None
) -> list[str]:
    """Right-pane detail for the selected event, wrapped to width. Compact mode
    reuses render_step (same as the line stepper); expanded pretty-prints the
    request/response as indented JSON. Error events omit the response.

    `resolve` is the trace's blob resolver, so a v2 trace shows its real
    payloads here instead of the sha markers they are stored as."""
    if expanded:
        raw: list[str] = [
            f"step {ev.seq}/{total - 1}  {ev.kind} '{ev.name}'"
            + ("  [live fork suffix]" if ev.live else ""),
            f"{_fmt_ts(ev.ts)}  {_ms(ev.duration_ms):.1f}ms",
            "",
            "request:",
        ]
        raw += _json_block(resolve_blobs(ev.request, resolve))
        if ev.error:
            raw += ["", f"ERROR {_err_field(ev.error, 'type')}: "
                        f"{_err_field(ev.error, 'message')}"]
        else:
            raw += ["", "response:"]
            raw += _json_block(resolve_blobs(ev.response, resolve))
    else:
        raw = render_step(ev, total, resolve).splitlines()
    out: list[str] = []
    for line in raw:
        out.extend(wrap_line(line, width))
    return out


def _json_block(value: Any) -> list[str]:
    try:
        return json.dumps(value, indent=2, default=repr).splitlines()
    except (TypeError, ValueError):  # pragma: no cover - default=repr makes this rare
        return [repr(value)]


def handle_key(state: TuiState, ch: int) -> str | None:
    """Pure state machine: mutate `state` for a keypress, return "quit" to
    exit or None otherwise. Uses state.body_h for paging so it needs no live
    terminal."""
    if state.mode == "filter":
        return _handle_filter_key(state, ch)
    n = len(state.order)
    if ch in (ord("q"), _ESC):
        return "quit"
    if ch in (ord("j"), KEY_DOWN):
        if n:
            state.sel = min(state.sel + 1, n - 1)
    elif ch in (ord("k"), KEY_UP):
        if n:
            state.sel = max(state.sel - 1, 0)
    elif ch == ord("g"):
        state.sel = 0
        state.top = 0
    elif ch == ord("G"):
        if n:
            state.sel = n - 1
    elif ch == KEY_NPAGE:
        if n:
            state.sel = min(state.sel + max(1, state.body_h), n - 1)
    elif ch == KEY_PPAGE:
        if n:
            state.sel = max(state.sel - max(1, state.body_h), 0)
    elif ch in _ENTERS or ch == ord("l"):
        state.expanded = not state.expanded
    elif ch == ord("/"):
        state.mode = "filter"
        state.prev_order = state.order
        state.prev_filter = state.filter_text
        state.filter_text = ""
    # KEY_RESIZE and any unknown key: no-op, redraw.
    return None


def _handle_filter_key(state: TuiState, ch: int) -> str | None:
    if ch in _ENTERS:
        state.mode = "normal"
        state.order = visible_order(state.events, state.filter_text)
        if state.sel >= len(state.order):
            state.sel = max(0, len(state.order) - 1)
        state.top = 0
    elif ch == _ESC:
        state.mode = "normal"
        state.filter_text = state.prev_filter
        state.order = state.prev_order
    elif ch in _BACKSPACES:
        state.filter_text = state.filter_text[:-1]
    elif 32 <= ch < 127:  # printable
        state.filter_text += chr(ch)
    return None


# -- curses shell (thin adapter; covered for no-crash + fallback) ------------


def run(trace: Trace) -> int | None:
    """Entry point. Returns 0 on clean quit, or None when the TUI can't run
    (no curses, or curses failed to initialize) so the caller falls back to the
    line stepper. An empty trace prints a message and returns 0 without curses."""
    if not trace.events:
        print("empty trace")
        return 0
    if curses is None:
        return None
    try:
        return int(curses.wrapper(_main_loop, trace))
    except curses.error:  # pragma: no cover - bad $TERM at runtime
        return None


def _main_loop(stdscr: Any, trace: Trace) -> int:  # pragma: no cover - needs a tty
    assert curses is not None
    curses.curs_set(0)
    if curses.has_colors():
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_RED, -1)
    state = TuiState(
        events=trace.events, total=len(trace.events),
        order=list(range(len(trace.events))), sel=0, top=0,
        resolve=trace.blob_resolver(),
    )
    while True:
        _draw(stdscr, state)
        try:
            ch = stdscr.getch()
        except KeyboardInterrupt:
            return 0
        if handle_key(state, ch) == "quit":
            return 0


def _addstr_clip(stdscr: Any, y: int, x: int, s: str, width: int, attr: int = 0) -> None:  # pragma: no cover - needs a tty
    """Write s at (y, x) truncated to width, swallowing curses errors at the
    screen edge and sanitizing non-printables."""
    if width <= 0 or x < 0 or y < 0:
        return
    safe = "".join(c if c.isprintable() else "." for c in s)[:width]
    try:
        stdscr.addnstr(y, x, safe, width, attr)
    except curses.error:
        pass


def _draw(stdscr: Any, state: TuiState) -> None:  # pragma: no cover - needs a tty
    assert curses is not None
    stdscr.erase()
    rows, cols = stdscr.getmaxyx()
    list_w, detail_x, detail_w = layout(cols)
    body_h = max(1, rows - 2)
    state.body_h = body_h
    state.top = clamp_scroll(state.sel, state.top, body_h)

    title = (f" rewind — {state.total} events "
             + (f"[filter: {state.filter_text}]" if state.mode == "filter"
                or state.filter_text else ""))
    _addstr_clip(stdscr, 0, 0, title.ljust(cols), cols, curses.A_REVERSE)

    seq_w, kind_w, time_w = 4, 6, 12
    name_w = max(6, list_w - seq_w - kind_w - time_w - 8)
    if not state.order:
        _addstr_clip(stdscr, 2, 0, "(no matching events)", list_w)
    for row in range(body_h):
        oi = state.top + row
        if oi >= len(state.order):
            break
        ev = state.events[state.order[oi]]
        line = list_row(ev, seq_w, kind_w, name_w, time_w)
        attr = curses.A_REVERSE if oi == state.sel else (
            curses.color_pair(1) if ev.error and curses.has_colors() else 0)
        _addstr_clip(stdscr, row + 1, 0, line.ljust(list_w), list_w, attr)

    for row in range(rows):  # vertical separator
        _addstr_clip(stdscr, row, list_w, "│", 1)

    if state.order:
        ev = state.events[state.order[state.sel]]
        for row, line in enumerate(
            detail_lines(ev, state.total, state.expanded, detail_w, state.resolve)
        ):
            if row >= body_h:
                break
            _addstr_clip(stdscr, row + 1, detail_x, line, detail_w)

    hint = " j/k move · g/G top/bottom · / filter · enter expand · q quit "
    _addstr_clip(stdscr, rows - 1, 0, hint.ljust(cols), cols, curses.A_DIM)
    stdscr.noutrefresh()
    curses.doupdate()
