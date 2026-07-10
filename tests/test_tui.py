"""Curses TUI stepper. All decision logic lives in PURE functions
(visible_order/clamp_scroll/layout/list_row/detail_lines/wrap_line/handle_key)
which are unit-tested here without a real terminal; the thin curses shell
(run/_draw/_main_loop) is covered only for no-crash + graceful fallback.
"""

from __future__ import annotations

import rewind.tui as tui
from rewind.tui import (
    KEY_DOWN,
    KEY_ENTER,
    KEY_NPAGE,
    KEY_PPAGE,
    KEY_RESIZE,
    KEY_UP,
    TuiState,
    clamp_scroll,
    detail_lines,
    handle_key,
    layout,
    list_row,
    visible_order,
    wrap_line,
)
from rewind.trace import Event, Trace


def _ev(seq, kind="llm", name="agent.llm", request=None, response=None, error=None):
    return Event(seq=seq, kind=kind, name=name, fingerprint=f"fp{seq}",
                 request=request if request is not None else {"prompt": f"q{seq}"},
                 response=response, error=error)


def _events(n=5):
    evs = [_ev(i) for i in range(n)]
    evs[2] = _ev(2, kind="tool", name="search", response={"results": ["x"]})
    evs[3] = _ev(3, error={"type": "RateLimitError", "message": "429 slow down"})
    return evs


def _state(n=5, **kw):
    evs = _events(n)
    base = dict(events=evs, total=n, order=list(range(n)), sel=0, top=0,
                filter_text="", body_h=3)
    base.update(kw)
    return TuiState(**base)


# -- pure: visible_order ----------------------------------------------------


def test_visible_order_filters_case_insensitive_substring():
    evs = _events()
    assert visible_order(evs, "") == [0, 1, 2, 3, 4]
    assert visible_order(evs, "SEARCH") == [2]          # matches name, case-insensitive
    assert visible_order(evs, "tool") == [2]            # matches kind
    assert visible_order(evs, "q1") == [1]              # matches request preview
    assert visible_order(evs, "zzz-nope") == []


# -- pure: clamp_scroll -----------------------------------------------------


def test_clamp_scroll_keeps_selection_visible():
    assert clamp_scroll(0, 5, 4) == 0            # sel above window -> jump up
    assert clamp_scroll(9, 0, 4) == 6            # sel below window -> scroll down
    assert clamp_scroll(3, 2, 4) == 2            # already visible -> no-op
    assert clamp_scroll(0, 0, 0) == 0            # degenerate height
    assert clamp_scroll(2, 5, 4) >= 0            # never negative


# -- pure: layout -----------------------------------------------------------


def test_layout_bounds_for_narrow_medium_wide_and_degenerate_cols():
    for cols in (100, 200, 40):
        list_w, detail_x, detail_w = layout(cols)
        assert 20 <= list_w <= 60
        assert list_w + detail_w <= cols
        assert detail_w >= 0
    for cols in (0, 1, 10):
        list_w, detail_x, detail_w = layout(cols)
        assert list_w >= 0 and detail_w >= 0
        assert list_w + detail_w <= cols


# -- pure: list_row ---------------------------------------------------------


def test_list_row_aligned_and_width_bounded():
    evs = _events()
    row = list_row(evs[0], seq_w=3, kind_w=6, name_w=20, time_w=12)
    total_w = 3 + 6 + 20 + 12 + 8
    assert len(row) <= total_w + 8
    err_row = list_row(evs[3], seq_w=3, kind_w=6, name_w=20, time_w=12)
    assert "ERR" in err_row or "RateLimit" in err_row
    long = list_row(_ev(9, name="a" * 80), seq_w=3, kind_w=6, name_w=20, time_w=12)
    assert "…" in long and "a" * 40 not in long  # truncated to name_w with ellipsis


# -- pure: detail_lines -----------------------------------------------------


def test_detail_lines_compact_matches_render_step():
    from rewind.cli import render_step
    ev = _events()[0]
    lines = detail_lines(ev, total=5, expanded=False, width=100)
    expected = render_step(ev, 5).splitlines()
    assert lines[: len(expected)] == expected
    assert all(len(line) <= 100 for line in detail_lines(ev, 5, False, 30))


def test_detail_lines_expanded_pretty_prints_and_wraps():
    ev = _ev(0, request={"prompt": "hello", "opts": {"n": 1}}, response={"text": "hi"})
    lines = detail_lines(ev, total=1, expanded=True, width=20)
    assert all(len(line) <= 20 for line in lines)
    blob = _ev(1, request={"blob": "x" * 200})
    assert all(len(line) <= 15 for line in detail_lines(blob, 2, True, 15))


def test_detail_lines_error_event_omits_response():
    ev = _events()[3]  # error event
    lines = detail_lines(ev, total=5, expanded=False, width=120)
    joined = "\n".join(lines)
    assert "ERROR" in joined and "RateLimitError" in joined
    assert "response:" not in joined


# -- pure: wrap_line --------------------------------------------------------


def test_wrap_line_hard_breaks_long_tokens():
    out = wrap_line("x" * 100, 10)
    assert all(len(line) <= 10 for line in out)
    assert "".join(out) == "x" * 100
    assert wrap_line("", 10) == [""]


# -- pure: handle_key -------------------------------------------------------


def test_handle_key_navigation_down_up_clamped():
    st = _state()
    handle_key(st, ord("j"))
    assert st.sel == 1
    handle_key(st, KEY_DOWN)
    assert st.sel == 2
    st.sel = 4
    handle_key(st, ord("j"))
    assert st.sel == 4  # clamped at last
    handle_key(st, ord("k"))
    assert st.sel == 3
    st.sel = 0
    handle_key(st, KEY_UP)
    assert st.sel == 0  # clamped at 0


def test_handle_key_top_bottom_and_paging():
    st = _state()
    st.sel = 3
    handle_key(st, ord("g"))
    assert st.sel == 0 and st.top == 0
    handle_key(st, ord("G"))
    assert st.sel == 4
    st.sel = 0
    handle_key(st, KEY_NPAGE)
    assert st.sel == min(0 + st.body_h, 4)
    handle_key(st, KEY_PPAGE)
    assert st.sel == 0


def test_handle_key_enter_toggles_expanded():
    st = _state()
    assert st.expanded is False
    handle_key(st, KEY_ENTER)
    assert st.expanded is True
    handle_key(st, ord("\n"))
    assert st.expanded is False


def test_handle_key_filter_mode_type_commit_cancel():
    st = _state()
    handle_key(st, ord("/"))
    assert st.mode == "filter"
    for ch in "search":
        handle_key(st, ord(ch))
    assert st.filter_text == "search"
    handle_key(st, 263)  # backspace
    assert st.filter_text == "searc"
    for ch in "h":
        handle_key(st, ord(ch))
    handle_key(st, KEY_ENTER)  # commit
    assert st.mode == "normal"
    assert st.order == [2]  # only the 'search' tool event
    assert st.sel == 0

    # ESC cancels a filter and restores the previous order.
    handle_key(st, ord("/"))
    for ch in "zzz":
        handle_key(st, ord(ch))
    handle_key(st, 27)  # ESC
    assert st.mode == "normal"
    assert st.order == [2]  # restored


def test_handle_key_filter_no_matches_empty_order():
    st = _state()
    handle_key(st, ord("/"))
    for ch in "nope":
        handle_key(st, ord(ch))
    handle_key(st, KEY_ENTER)
    assert st.order == []
    handle_key(st, ord("j"))  # nav is a safe no-op
    assert st.sel == 0


def test_handle_key_quit_and_resize_and_unknown():
    st = _state()
    assert handle_key(st, ord("q")) == "quit"
    assert handle_key(st, 27) == "quit"  # ESC in normal mode
    assert handle_key(st, KEY_RESIZE) is None
    assert handle_key(st, ord("Z")) is None  # unknown key, no raise


# -- shell: run() + fallback ------------------------------------------------


def test_run_empty_trace_prints_and_returns_zero(capsys):
    assert tui.run(Trace(events=[])) == 0
    assert "empty trace" in capsys.readouterr().out


def test_run_returns_none_when_curses_missing(monkeypatch):
    monkeypatch.setattr(tui, "curses", None)
    assert tui.run(Trace(events=_events())) is None


# -- CLI routing (cmd_show --tui / --no-tui / -i) ---------------------------


def _write_trace(tmp_path):
    tr = Trace(events=_events())
    p = tmp_path / "t.rewind"
    tr.dump(p)
    return str(p)


def test_tui_supported_false_when_not_a_tty():
    from rewind.cli import _tui_supported
    # Under pytest capture stdin/stdout are not TTYs.
    assert _tui_supported() is False


def test_cmd_show_tui_flag_falls_back_with_message_when_unsupported(tmp_path, capsys, monkeypatch):
    from rewind.cli import main
    monkeypatch.setattr("builtins.input", lambda *a: "q")
    rc = main(["show", "--tui", _write_trace(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "line stepper" in captured.err.lower() or "unavailable" in captured.err.lower()
    assert "Traceback" not in captured.err


def test_cmd_show_no_tui_forces_line_stepper(tmp_path, monkeypatch, capsys):
    from rewind import cli
    monkeypatch.setattr(cli, "_tui_supported", lambda: True)  # pretend a TTY

    def _boom(_trace):
        raise AssertionError("tui.run must not be called under --no-tui")

    monkeypatch.setattr("rewind.tui.run", _boom)
    monkeypatch.setattr("builtins.input", lambda *a: "q")
    rc = cli.main(["show", "-i", "--no-tui", _write_trace(tmp_path)])
    assert rc == 0
