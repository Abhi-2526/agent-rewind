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

from .accounting import ModelPrice, account
from .diff import diff_traces, render_text
from .errors import TraceFormatError
from .trace import Event, Trace, resolve_blobs


def _fmt_ts(ts: float) -> str:
    """Wall-clock time of an event, millisecond precision: 14:32:07.123.

    Tolerant of a corrupt/non-finite timestamp (a hand-edited or foreign
    trace): the CLI is a viewer and must never crash on bad input.
    """
    try:
        return time.strftime("%H:%M:%S", time.localtime(ts)) + f".{int(ts * 1000) % 1000:03d}"
    except (ValueError, OverflowError, OSError, TypeError):
        return "??:??:??.???"


def _ms(v: object) -> float:
    """A duration_ms for display: a foreign/hand-edited trace may carry a
    non-numeric value; the viewer coerces it to 0.0 rather than crashing."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def _err_field(error: "dict[str, str] | None", key: str) -> str:
    """Read a field from an event's error dict defensively -- a redactor may
    have reshaped it, or a foreign trace may omit the recorder-standard keys."""
    if not isinstance(error, dict):
        return "?"
    return str(error.get(key, "?"))


def _preview(value: Any, width: int = 60, resolve: Any = None) -> str:
    # Inline any externalized (v2) content first: a viewer that prints
    # {"__rewind_blob__": {"sha256": ...}} where the prompt should be is
    # useless, and blob resolution is exactly what `resolve` is for.
    value = resolve_blobs(value, resolve)
    s = json.dumps(value, default=repr) if not isinstance(value, str) else value
    s = s.replace("\n", "\\n")
    return s if len(s) <= width else s[: width - 3] + "..."


def render_step(ev: Event, total: int, resolve: Any = None) -> str:
    """One event, fully expanded -- shared by --interactive and tests."""
    status = (
        f"ERROR {_err_field(ev.error, 'type')}: {_err_field(ev.error, 'message')}"
        if ev.error else "ok"
    )
    live = "  [live fork suffix]" if ev.live else ""
    lines = [
        f"step {ev.seq}/{total - 1}  {ev.kind} '{ev.name}'  "
        f"{_fmt_ts(ev.ts)}  {_ms(ev.duration_ms):.1f}ms  {status}{live}",
        f"  request:  {_preview(ev.request, 100, resolve)}",
    ]
    if not ev.error:
        lines.append(f"  response: {_preview(ev.response, 100, resolve)}")
    return "\n".join(lines)


def _interactive(trace: Trace) -> int:
    """Minimal stepper: n(ext) p(rev) j <step> q(uit). Stdlib only."""
    if not trace.events:
        print("empty trace")
        return 0
    pos = 0
    total = len(trace.events)
    resolve = trace.blob_resolver()
    print("commands: n=next  p=prev  j <step>=jump  q=quit\n")
    while True:
        print(render_step(trace.events[pos], total, resolve))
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


def _tui_supported() -> bool:
    """True only when the full-screen curses TUI can actually run: curses is
    importable and both stdin and stdout are real terminals (so it stays off
    under pytest capture, pipes, and CI)."""
    try:
        import curses  # noqa: F401
    except ImportError:
        return False
    return sys.stdin.isatty() and sys.stdout.isatty()


def cmd_show(args: argparse.Namespace) -> int:
    trace = Trace.open(args.trace)
    # `-i` auto-upgrades to the full-screen TUI on a real terminal; `--tui`
    # asks for it explicitly; `--no-tui` forces the plain line stepper. Any
    # unsupported/failed TUI falls back to the line stepper, never a crash.
    want_interactive = args.interactive or getattr(args, "tui", False)
    if want_interactive:
        if not getattr(args, "no_tui", False) and _tui_supported():
            from . import tui

            rc = tui.run(trace)
            if rc is not None:
                return rc
            if getattr(args, "tui", False):
                print("rewind: TUI could not start; using the line stepper",
                      file=sys.stderr)
        elif getattr(args, "tui", False):
            print("rewind: TUI unavailable (needs a terminal); using the line "
                  "stepper", file=sys.stderr)
        return _interactive(trace)
    meta = f"  meta={trace.meta}" if trace.meta else ""
    print(f"trace v{trace.version}  events={len(trace)}{meta}\n")
    resolve = trace.blob_resolver()
    for ev in trace:
        status = f"ERR {_err_field(ev.error, 'type')}" if ev.error else "ok"
        live = " (live)" if ev.live else ""
        print(f"[{ev.seq:>3}] {_fmt_ts(ev.ts)}  {ev.kind:<6} {ev.name:<28} "
              f"{status:<16} {_ms(ev.duration_ms):>7.1f}ms{live}")
        if args.verbose:
            print(f"      req:  {_preview(ev.request, 100, resolve)}")
            if ev.error:
                print(f"      err:  {_preview(_err_field(ev.error, 'message'), 100)}")
            else:
                print(f"      resp: {_preview(ev.response, 100, resolve)}")
    return 0


def _parse_price_overrides(
    specs: "list[str] | None", prices_file: "str | None"
) -> dict[str, ModelPrice]:
    """Build a price-override map from `--prices-file` (a JSON object of
    model -> [in, out] or {"input":, "output":}) and repeated `--price
    MODEL=IN/OUT` flags (which win over the file). Raises ValueError with a
    one-line message on any malformed input."""
    prices: dict[str, ModelPrice] = {}
    if prices_file:
        try:
            with open(prices_file, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"could not read --prices-file {prices_file!r}: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"--prices-file {prices_file!r} must be a JSON object")
        for model, val in data.items():
            if isinstance(val, dict):
                inp, out = val.get("input"), val.get("output")
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                inp, out = val
            else:
                raise ValueError(f"--prices-file entry {model!r} must be [in, out] or "
                                 f'{{"input":..,"output":..}}')
            prices[str(model)] = _make_price(str(model), inp, out)
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"--price {spec!r} must look like MODEL=IN/OUT")
        model, _, rhs = spec.partition("=")
        if "/" not in rhs:
            raise ValueError(f"--price {spec!r}: rate must be IN/OUT (USD per 1M tokens)")
        in_s, _, out_s = rhs.partition("/")
        prices[model.strip()] = _make_price(model, in_s, out_s)
    return prices


def _make_price(model: str, inp: Any, out: Any) -> ModelPrice:
    try:
        i, o = float(inp), float(out)
    except (TypeError, ValueError):
        raise ValueError(f"price for {model!r} must be numbers, got {inp!r}/{out!r}") from None
    if i < 0 or o < 0:
        raise ValueError(f"price for {model!r} must be non-negative")
    return ModelPrice(input=i, output=o)


def _fmt_cost(c: float) -> str:
    if c <= 0:
        return "$0.00"
    return f"${c:.2f}" if c >= 0.10 else f"${c:.4f}"


def cmd_stats(args: argparse.Namespace) -> int:
    trace = Trace.open(args.trace)
    try:
        prices = _parse_price_overrides(
            getattr(args, "price", None), getattr(args, "prices_file", None)
        )
    except ValueError as e:
        print(f"rewind: error: {e}", file=sys.stderr)
        return 2
    llm = [e for e in trace if e.kind == "llm"]
    tools = [e for e in trace if e.kind == "tool"]
    mem = [e for e in trace if e.kind == "memory"]
    errors = [e for e in trace if e.error]
    total_ms = sum(_ms(e.duration_ms) for e in trace)
    try:
        started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(trace.created_at))
    except (ValueError, OverflowError, OSError, TypeError):
        started = "unknown"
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
              f"{_err_field(first.error, 'type')}: "
              f"{_preview(_err_field(first.error, 'message'))}")
    if llm:
        _print_accounting(trace, prices, show_cost=not getattr(args, "no_cost", False))
    return 0


def _print_accounting(
    trace: Trace, prices: dict[str, ModelPrice], *, show_cost: bool
) -> None:
    acct = account(trace, prices=prices)
    if not acct.per_model:
        return
    name_w = max(20, *(len(m.model) for m in acct.per_model))
    header = f"\ntokens & cost{' (estimated)' if show_cost else ''}:"
    print(header)
    cols = f"  {'model':<{name_w}} {'calls':>6} {'input':>10} {'output':>10}"
    if show_cost:
        cols += f" {'cost':>10}"
    print(cols)
    for m in acct.per_model:
        row = (f"  {m.model:<{name_w}} {m.calls:>6} "
               f"{m.input_tokens:>10} {m.output_tokens:>10}")
        if show_cost:
            row += f" {(_fmt_cost(m.cost) if m.priced else 'n/a'):>10}"
        print(row)
    total = (f"  {'total':<{name_w}} {sum(m.calls for m in acct.per_model):>6} "
             f"{acct.total_input_tokens:>10} {acct.total_output_tokens:>10}")
    if show_cost:
        priced = [m for m in acct.per_model if m.priced]
        if not priced:
            # Nothing had a price: don't render a definitive "$0.00" that reads
            # as "this run was free".
            total_cost = "n/a"
        elif acct.unpriced_models:
            # Some models are unpriced: the total is a lower bound, not exact.
            total_cost = _fmt_cost(acct.total_cost) + "+"
        else:
            total_cost = _fmt_cost(acct.total_cost)
        total += f" {total_cost:>10}"
    print(total)
    if acct.calls_without_usage:
        n_llm = sum(m.calls for m in acct.per_model)
        print(f"  note: {acct.calls_without_usage} of {n_llm} llm calls had no "
              f"recorded usage; their tokens are not counted (e.g. streams without "
              f"stream_options include_usage).")
    if show_cost and acct.unpriced_models:
        print(f"  note: no built-in price for {', '.join(acct.unpriced_models)} "
              f"(shown as n/a; set with --price MODEL=IN/OUT)")
    if show_cost:
        print("  * cost is an ESTIMATE from built-in list prices (USD per 1M "
              "tokens); override with --price MODEL=IN/OUT or --prices-file.")


def cmd_diff(args: argparse.Namespace) -> int:
    diff = diff_traces(args.trace_a, args.trace_b)
    print(render_text(diff, context=args.context, verbose=args.verbose))
    return 1 if diff.diverged else 0  # CI-friendly exit code


def cmd_compact(args: argparse.Namespace) -> int:
    """Gzip a finished trace for archival. Same format inside; `rewind` and
    `Trace.load/open` read it transparently (eagerly -- gzip has no random
    access). Live recording stays uncompressed on purpose: per-line flush is
    the crash-safety guarantee. Repeated-history JSONL typically shrinks
    10-50x. Blobs (`<trace>.blobs/`) stay in place -- a compacted
    `run.rewind.gz` keeps resolving against `run.rewind.blobs/`."""
    import gzip
    import os
    import shutil
    from pathlib import Path

    from .trace import _is_gzipped, blob_dir_for

    src = Path(args.trace)
    if not src.exists():
        print(f"rewind: error: trace file not found: {src}", file=sys.stderr)
        return 2
    if _is_gzipped(src):
        print(f"rewind: error: {src} is already gzip-compacted", file=sys.stderr)
        return 2
    Trace.open(src)  # validate before archiving: refuse to compact garbage
    out = Path(args.output) if args.output else Path(str(src) + ".gz")
    # Opening `out` for writing TRUNCATES it before a byte of `src` is read, so
    # an output that resolves to the input destroys the trace -- and the size
    # line printed below is stat()'d afterwards, so it would even report
    # success. samefile(), not string equality: `-o /abs/path/to/run.rewind`
    # from that directory is the same file spelled differently.
    if out.exists() and os.path.samefile(src, out):
        print(
            f"rewind: error: output {out} is the input trace; compacting in "
            f"place would destroy it. Omit -o (writes {src}.gz) or choose a "
            f"different path.",
            file=sys.stderr,
        )
        return 2
    if out.exists() and not getattr(args, "force", False):
        print(
            f"rewind: error: {out} already exists; refusing to overwrite. "
            f"Pass --force to replace it.",
            file=sys.stderr,
        )
        return 2
    with open(src, "rb") as fin, gzip.open(out, "wb", compresslevel=9) as fout:
        shutil.copyfileobj(fin, fout)
    before, after = src.stat().st_size, out.stat().st_size
    print(f"{src} ({before:,} B) -> {out} ({after:,} B), "
          f"{before / max(after, 1):.1f}x smaller")
    src_blobs = blob_dir_for(src)
    if src_blobs.is_dir():
        out_blobs = blob_dir_for(out)
        if out_blobs != src_blobs:
            shutil.copytree(src_blobs, out_blobs, dirs_exist_ok=True)
            print(f"copied blob directory -> {out_blobs}")
        else:
            print(f"blobs stay at {src_blobs} (resolved automatically)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rewind", description="Record, replay, and time-travel-debug LLM agent runs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_show = sub.add_parser("show", help="step through a trace")
    p_show.add_argument("trace")
    p_show.add_argument("-v", "--verbose", action="store_true")
    p_show.add_argument("-i", "--interactive", action="store_true",
                        help="step through events one at a time (full-screen TUI "
                             "on a terminal, line stepper otherwise)")
    p_show.add_argument("--tui", action="store_true",
                        help="force the full-screen curses stepper (falls back to "
                             "the line stepper if unavailable)")
    p_show.add_argument("--no-tui", action="store_true",
                        help="force the plain line stepper even on a terminal")
    p_show.set_defaults(func=cmd_show)

    p_stats = sub.add_parser("stats", help="summarize a trace")
    p_stats.add_argument("trace")
    p_stats.add_argument(
        "--price", action="append", metavar="MODEL=IN/OUT",
        help="override the per-1M-token price for MODEL (e.g. gpt-4o=2.5/10); repeatable",
    )
    p_stats.add_argument(
        "--prices-file", metavar="PATH",
        help="JSON file of model -> [in, out] price overrides (USD per 1M tokens)",
    )
    p_stats.add_argument(
        "--no-cost", action="store_true", help="show token counts only, no cost estimate",
    )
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

    p_compact = sub.add_parser(
        "compact", help="gzip a finished trace for archival (loads transparently)"
    )
    p_compact.add_argument("trace")
    p_compact.add_argument("-o", "--output", metavar="PATH",
                           help="output path (default: <trace>.gz)")
    p_compact.add_argument("-f", "--force", action="store_true",
                           help="overwrite the output file if it already exists")
    p_compact.set_defaults(func=cmd_compact)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (TraceFormatError, OSError) as e:
        # Bad input file (missing, corrupt, a directory, permission denied),
        # not a bug: a one-line diagnosis beats a traceback.
        print(f"rewind: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
