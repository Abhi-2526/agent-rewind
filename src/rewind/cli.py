"""CLI: `rewind show|stats|diff <trace>` plus an interactive stepper.

argparse and input(), not typer/textual -- the zero-dependency core is a
feature. A full-screen TUI can arrive later behind an extra.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from .diff import diff_traces, render_text
from .trace import Event, Trace


def _fmt_ts(ts: float) -> str:
    """Wall-clock time of an event, millisecond precision: 14:32:07.123."""
    return time.strftime("%H:%M:%S", time.localtime(ts)) + f".{int(ts * 1000) % 1000:03d}"


def _preview(value: Any, width: int = 60) -> str:
    s = json.dumps(value, default=repr) if not isinstance(value, str) else value
    s = s.replace("\n", "\\n")
    return s if len(s) <= width else s[: width - 3] + "..."


def render_step(ev: Event, total: int) -> str:
    """One event, fully expanded -- shared by --interactive and tests."""
    status = f"ERROR {ev.error['type']}: {ev.error['message']}" if ev.error else "ok"
    live = "  [live fork suffix]" if ev.live else ""
    lines = [
        f"step {ev.seq}/{total - 1}  {ev.kind} '{ev.name}'  "
        f"{_fmt_ts(ev.ts)}  {ev.duration_ms:.1f}ms  {status}{live}",
        f"  request:  {_preview(ev.request, 100)}",
    ]
    if not ev.error:
        lines.append(f"  response: {_preview(ev.response, 100)}")
    return "\n".join(lines)


def _interactive(trace: Trace) -> int:
    """Minimal stepper: n(ext) p(rev) j <step> q(uit). Stdlib only."""
    if not trace.events:
        print("empty trace")
        return 0
    pos = 0
    total = len(trace.events)
    print("commands: n=next  p=prev  j <step>=jump  q=quit\n")
    while True:
        print(render_step(trace.events[pos], total))
        try:
            cmd = input("rewind> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return 0
        if cmd in ("q", "quit", "exit"):
            return 0
        if cmd in ("n", "", "next"):
            pos = min(pos + 1, total - 1)
        elif cmd in ("p", "prev"):
            pos = max(pos - 1, 0)
        elif cmd.startswith("j"):
            try:
                pos = max(0, min(int(cmd.split()[1]), total - 1))
            except (IndexError, ValueError):
                print("usage: j <step>")
        else:
            print("commands: n, p, j <step>, q")


def cmd_show(args: argparse.Namespace) -> int:
    trace = Trace.load(args.trace)
    if args.interactive:
        return _interactive(trace)
    meta = f"  meta={trace.meta}" if trace.meta else ""
    print(f"trace v{trace.version}  events={len(trace)}{meta}\n")
    for ev in trace:
        status = f"ERR {ev.error['type']}" if ev.error else "ok"
        live = " (live)" if ev.live else ""
        print(f"[{ev.seq:>3}] {_fmt_ts(ev.ts)}  {ev.kind:<4} {ev.name:<28} "
              f"{status:<16} {ev.duration_ms:>7.1f}ms{live}")
        if args.verbose:
            print(f"      req:  {_preview(ev.request, 100)}")
            if ev.error:
                print(f"      err:  {_preview(ev.error['message'], 100)}")
            else:
                print(f"      resp: {_preview(ev.response, 100)}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    trace = Trace.load(args.trace)
    llm = [e for e in trace if e.kind == "llm"]
    tools = [e for e in trace if e.kind == "tool"]
    mem = [e for e in trace if e.kind == "memory"]
    errors = [e for e in trace if e.error]
    total_ms = sum(e.duration_ms for e in trace)
    started = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(trace.created_at)
    )
    print(f"recorded:  {started}")
    print(
        f"events:    {len(trace)}  "
        f"(llm={len(llm)}, tool={len(tools)}, memory={len(mem)})"
    )
    print(f"errors:    {len(errors)}")
    print(f"duration:  {total_ms:.0f}ms recorded live time")
    if errors:
        first = errors[0]
        print(f"first err: step {first.seq} {first.kind} '{first.name}': "
              f"{first.error['type']}: {_preview(first.error['message'])}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    diff = diff_traces(args.trace_a, args.trace_b)
    print(render_text(diff, context=args.context, verbose=args.verbose))
    return 1 if diff.diverged else 0  # CI-friendly exit code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rewind", description="Record, replay, and time-travel-debug LLM agent runs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_show = sub.add_parser("show", help="step through a trace")
    p_show.add_argument("trace")
    p_show.add_argument("-v", "--verbose", action="store_true")
    p_show.add_argument("-i", "--interactive", action="store_true",
                        help="step through events one at a time")
    p_show.set_defaults(func=cmd_show)

    p_stats = sub.add_parser("stats", help="summarize a trace")
    p_stats.add_argument("trace")
    p_stats.set_defaults(func=cmd_stats)

    p_diff = sub.add_parser(
        "diff", help="semantically diff two runs; exit 1 if they diverged"
    )
    p_diff.add_argument("trace_a")
    p_diff.add_argument("trace_b")
    p_diff.add_argument("-v", "--verbose", action="store_true")
    p_diff.add_argument("-c", "--context", type=int, default=1,
                        help="equal events to show around each change")
    p_diff.set_defaults(func=cmd_diff)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
