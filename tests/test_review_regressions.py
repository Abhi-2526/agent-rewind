"""Regression tests for the bugs found in the v0.7.0 external review.

Every test here failed before its fix. They are grouped by the bug they pin,
and each docstring states the *observable* failure, not the implementation --
so a future refactor that reintroduces the behavior fails loudly with a
description of what the user would have seen.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
import warnings

import pytest

import rewind
from rewind import cli
from rewind.errors import DivergenceError, ReplayedError


# -- 1. `rewind compact` could destroy the trace it was compacting ------------


def _record_simple(path, n=5):
    @rewind.tool(name="step")
    def step(i):
        return "x" * 100

    with rewind.record(str(path)):
        for i in range(n):
            step(i)
    return path


def test_compact_refuses_to_write_over_its_input(tmp_path, capsys):
    """`rewind compact t -o t` used to TRUNCATE t (gzip opens the output for
    writing before the input is read), then print a success line whose sizes
    were stat()'d after the truncation. The trace was unrecoverable."""
    trace = _record_simple(tmp_path / "run.rewind")
    before = trace.read_bytes()

    rc = cli.main(["compact", str(trace), "-o", str(trace)])

    assert rc == 2
    assert trace.read_bytes() == before, "compact destroyed its own input"
    assert len(rewind.Trace.load(str(trace)).events) == 5
    assert "would destroy it" in capsys.readouterr().err


def test_compact_refuses_input_spelled_as_a_different_path(tmp_path, monkeypatch, capsys):
    """Same file, different spelling: a string comparison would not catch this,
    which is why the guard is os.path.samefile."""
    trace = _record_simple(tmp_path / "run.rewind")
    before = trace.read_bytes()
    monkeypatch.chdir(tmp_path)

    rc = cli.main(["compact", "run.rewind", "-o", str(tmp_path / "run.rewind")])

    assert rc == 2
    assert trace.read_bytes() == before
    assert "would destroy it" in capsys.readouterr().err


def test_compact_refuses_to_clobber_an_existing_output_without_force(tmp_path, capsys):
    """`-o` silently replaced any existing file -- including another valid
    trace -- with no prompt and no --force."""
    src = _record_simple(tmp_path / "src.rewind", n=3)
    victim = _record_simple(tmp_path / "victim.rewind", n=1)
    before = victim.read_bytes()

    rc = cli.main(["compact", str(src), "-o", str(victim)])

    assert rc == 2
    assert victim.read_bytes() == before
    assert "--force" in capsys.readouterr().err

    # ...and --force is the documented way through.
    assert cli.main(["compact", str(src), "-o", str(victim), "--force"]) == 0
    assert victim.read_bytes()[:2] == b"\x1f\x8b"
    assert len(rewind.Trace.load(str(victim)).events) == 3


def test_compact_still_works_with_the_default_output(tmp_path):
    trace = _record_simple(tmp_path / "run.rewind")
    assert cli.main(["compact", str(trace)]) == 0
    out = tmp_path / "run.rewind.gz"
    assert out.exists() and out.read_bytes()[:2] == b"\x1f\x8b"
    assert len(rewind.Trace.load(str(out)).events) == 5


# -- 2. blob externalization (v2) was invisible to matching/diff/display ------


BIG_PROMPT = "The quarterly revenue analysis shows " * 400  # ~14 KB


@rewind.llm(name="bigcall")
def _bigcall(prompt):
    return "ANSWER " * 400


def test_fuzzy_matching_sees_through_blob_markers(tmp_path):
    """On a v2 trace the recorded request is a {"__rewind_blob__": {...}}
    marker. Fuzzy matching compared the incoming prompt against the SHA, scored
    0.06 on a 99.8%-identical request, and raised a spurious DivergenceError --
    failing exactly on the drift case fuzzy exists to absorb."""
    path = tmp_path / "big.rewind"
    with rewind.record(str(path), externalize=1000):
        _bigcall(BIG_PROMPT)

    edited = BIG_PROMPT[:-30] + "SLIGHTLY DIFFERENT ENDING HERE"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rewind.replay(str(path), match="fuzzy"):
            _bigcall(edited)  # must not raise


def test_diff_of_externalized_and_plain_recordings_is_equal(tmp_path):
    """Two recordings of the SAME run -- one with externalize=, one without --
    reported "1 changed / first divergence at step 0" and exit 1, because the
    identity hash covered the blob marker rather than the content it stands
    for. That breaks the documented CI gate on a run that did not change."""
    big, plain = tmp_path / "big.rewind", tmp_path / "plain.rewind"
    with rewind.record(str(big), externalize=1000):
        _bigcall(BIG_PROMPT)
    with rewind.record(str(plain)):
        _bigcall(BIG_PROMPT)

    diff = rewind.diff_traces(str(big), str(plain))

    assert not diff.diverged, rewind.render_text(diff)
    assert diff.summary()["equal"] == 1
    assert cli.main(["diff", str(big), str(plain)]) == 0


def test_show_renders_blob_content_not_the_sha_marker(tmp_path, capsys):
    """`rewind show -v` printed {"__rewind_blob__": {"sha256": ...}} where the
    prompt should be -- a debugger that cannot show you the payload."""
    path = tmp_path / "big.rewind"
    with rewind.record(str(path), externalize=1000):
        _bigcall(BIG_PROMPT)

    assert cli.main(["show", str(path), "-v", "--no-tui"]) == 0
    out = capsys.readouterr().out
    assert "__rewind_blob__" not in out
    assert "The quarterly revenue analysis" in out


def test_tui_detail_pane_resolves_blobs(tmp_path):
    from rewind import tui

    path = tmp_path / "big.rewind"
    with rewind.record(str(path), externalize=1000):
        _bigcall(BIG_PROMPT)
    trace = rewind.Trace.open(str(path))

    lines = tui.detail_lines(
        trace.events[0], len(trace.events), True, 200, trace.blob_resolver()
    )

    body = "\n".join(lines)
    assert "__rewind_blob__" not in body
    assert "quarterly revenue" in body


def test_resolve_blobs_is_the_inverse_of_externalize(tmp_path):
    """The read-side helper must reproduce EXACTLY the inline shape, or the
    v2/v1 equivalence the three tests above rely on is accidental."""
    from rewind.trace import resolve_blobs

    payload = {"text": "y" * 2000, "raw": b"\x00\xff" * 900, "small": "keep me"}
    big, plain = tmp_path / "b.rewind", tmp_path / "p.rewind"

    @rewind.tool(name="echo")
    def echo(**kw):
        return payload

    with rewind.record(str(big), externalize=1000):
        echo(**payload)
    with rewind.record(str(plain)):
        echo(**payload)

    tb, tp = rewind.Trace.open(str(big)), rewind.Trace.open(str(plain))
    assert tb.version == 2 and tp.version == 1
    for field in ("request", "response"):
        resolved = resolve_blobs(getattr(tb.events[0], field), tb.blob_resolver())
        assert resolved == getattr(tp.events[0], field)


def test_resolve_blobs_leaves_unreadable_markers_alone(tmp_path):
    """A viewer must never crash on a trace whose .blobs/ directory went
    missing; replay still fails loudly (blob_resolver raises)."""
    from rewind.trace import resolve_blobs

    marker = {"__rewind_blob__": {"sha256": "deadbeef", "bytes": 9, "kind": "str"}}

    def boom(_sha):
        raise OSError("gone")

    assert resolve_blobs({"a": marker}, boom) == {"a": marker}


# -- 3. a decorated METHOD recorded `self` -----------------------------------


@dataclasses.dataclass
class _StatefulAgent:
    """A dataclass on purpose: `to_jsonable` serializes it STRUCTURALLY, so the
    mutating `history` field really did land in the request. A plain object
    degrades to an address-stripped `__repr__` marker, which is constant and
    hides the bug -- agent frameworks use dataclasses and pydantic models, so
    the structural case is the one that matters."""

    api_key: str
    history: list

    @rewind.llm(name="StatefulAgent.step")
    def step(self, prompt):
        self.history.append(prompt)
        return "ok " + prompt


def test_decorated_method_replays_without_diverging(tmp_path):
    """Replay does not execute the body, so state the body mutates never
    advances -- and while `self` was part of the request, that frozen state was
    part of the NEXT call's fingerprint. Replaying the byte-identical program
    raised DivergenceError at step 1 and blamed the user's code for it."""
    path = tmp_path / "method.rewind"
    with rewind.record(str(path)):
        a = _StatefulAgent("sk-SECRET", [])
        assert a.step("one") == "ok one"
        assert a.step("two") == "ok two"

    b = _StatefulAgent("sk-SECRET", [])
    with rewind.replay(str(path)):  # must not raise
        assert b.step("one") == "ok one"
        assert b.step("two") == "ok two"


def test_decorated_method_does_not_write_instance_state_to_disk(tmp_path):
    """Serializing the receiver dragged every attribute onto disk, api keys
    included -- with nothing in the redaction docs to warn you."""
    path = tmp_path / "method.rewind"
    with rewind.record(str(path)):
        _StatefulAgent("sk-SECRET-XYZ", []).step("one")

    raw = path.read_text()
    assert "sk-SECRET-XYZ" not in raw
    request = rewind.Trace.load(str(path)).events[0].request
    assert request["args"][0] == {"__rewind_receiver__": "_StatefulAgent"}


def test_receiver_marker_keeps_different_classes_distinct(tmp_path):
    """Dropping the receiver must not collapse two classes' calls into one
    identity -- parallel/strict matching relies on them staying separable."""

    class A:
        @rewind.llm(name="shared")
        def go(self, x):
            return "A"

    class B:
        @rewind.llm(name="shared")
        def go(self, x):
            return "B"

    path = tmp_path / "two.rewind"
    with rewind.record(str(path)):
        A().go(1)
        B().go(1)

    evs = rewind.Trace.load(str(path)).events
    assert evs[0].fingerprint != evs[1].fingerprint


def test_plain_functions_still_record_all_positional_args(tmp_path):
    """The receiver rule keys off a first parameter named self/cls; an ordinary
    function must be completely unaffected."""

    @rewind.tool(name="plain")
    def plain(a, b):
        return a + b

    path = tmp_path / "plain.rewind"
    with rewind.record(str(path)):
        plain(2, 3)

    assert rewind.Trace.load(str(path)).events[0].request["args"] == [2, 3]


# -- 4. replay errors could not cross a process boundary ---------------------


@pytest.mark.parametrize(
    "exc",
    [
        ReplayedError("RateLimitError", "429 slow down", 3),
        DivergenceError(2, "payload differs", {"kind": "llm"}, {"kind": "llm"}),
    ],
    ids=["replayed", "divergence"],
)
def test_rewind_errors_survive_pickle_and_copy(exc):
    """Both classes take custom __init__ signatures and left `args` as the
    rendered message, so pickle's default exception reduction called
    cls(<one string>) and raised TypeError. An agent fanning work over a
    ProcessPoolExecutor saw that instead of the error it actually hit."""
    for revived in (pickle.loads(pickle.dumps(exc)), copy.copy(exc)):
        assert type(revived) is type(exc)
        assert revived.step == exc.step
        assert str(revived) == str(exc)


def test_synthetic_replayed_subclass_degrades_to_the_base_on_pickle():
    """`make_replayed_error` builds `Replayed_<Base>` classes at runtime, which
    cannot be looked up by name in a receiving process. Reducing to the base
    keeps `except ReplayedError` and the recorded fields intact."""
    from rewind.errors import make_replayed_error

    err = make_replayed_error(
        {"type": "ValueError", "message": "boom", "module": "builtins",
         "qualname": "ValueError"},
        7,
    )
    assert isinstance(err, ValueError)  # synthetic subclass at raise time

    revived = pickle.loads(pickle.dumps(err))
    assert isinstance(revived, ReplayedError)
    assert (revived.original_type, revived.step) == ("ValueError", 7)


# -- 5. fuzzy similarity was quadratic on realistic prompts ------------------


def test_lexical_similarity_is_bounded_on_large_inputs():
    """`autojunk=False` (needed for correctness) left difflib fully quadratic:
    one 40 KB comparison measured ~18 SECONDS, and fuzzy matching runs up to
    `window` of them per call, so a realistic replay effectively hung."""
    import time

    from rewind.similarity import lexical_similarity

    a = "lorem ipsum dolor sit amet " * 1500  # ~40 KB
    b = a[:-40] + "CHANGED TAIL"

    t0 = time.perf_counter()
    score = lexical_similarity(a, b)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"lexical_similarity took {elapsed:.1f}s on 40 KB"
    assert score > 0.8, "bounding the differ must not destroy the score"


def test_similarity_bounding_preserves_ordering():
    """Sampling head+tail must still rank a near-identical pair above a
    clearly-different one, or fuzzy matching picks the wrong event."""
    from rewind.similarity import lexical_similarity

    base = "shared boilerplate instructions. " * 800
    near = base + "please summarize the Q3 revenue figures"
    far = base + "translate the following poem into Finnish instead"

    assert lexical_similarity(near, near + "!") > lexical_similarity(near, far)
