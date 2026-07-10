"""pytest plugin: golden-trace tests for agents.

    @pytest.mark.rewind_trace("traces/flight.rewind")
    def test_flight(rewind_session):
        result = run_agent("find me a flight")
        assert "SFO" in result["final"]

Default run: the trace replays offline -- strict matching, no API key, $0.
`pytest --rewind-record`: marked tests run LIVE and (re-)record their
golden traces. The cassette workflow, one flag.

Relative trace paths resolve against the test file's directory, so golden
traces live next to the tests that own them.

This module is loaded by pytest via the `pytest11` entry point and is the
only place rewind imports pytest -- the core package stays zero-dependency.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import Iterator

import pytest

from .session import Session, UnconsumedEventsWarning, record, replay

# Any char outside this set is percent-escaped when turning a pytest callspec
# id into a filename component. The set excludes '%' itself, so the escaping is
# reversible and therefore INJECTIVE -- distinct ids never collide onto one file.
_UNSAFE_ID_CHAR = re.compile(r"[^A-Za-z0-9._-]")


def _safe_param_id(cid: str) -> str:
    """Filesystem-safe, injective encoding of a parametrization id.

    A lossy substitution (e.g. '/' -> '_') collides distinct params: 'a/b' and
    'a_b' both become 'a_b', so under --rewind-record one param's golden silently
    clobbers the other's and they diverge on replay. Percent-escaping every
    unsafe char (including '%', which maps to '%25') is reversible, so distinct
    ids map to distinct names while ordinary ids like 'us-east-1' stay readable.
    """
    return _UNSAFE_ID_CHAR.sub(lambda m: f"%{ord(m.group()):02X}", cid)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("rewind")
    group.addoption(
        "--rewind-record",
        action="store_true",
        default=False,
        help="run rewind_trace-marked tests live and (re-)record their golden traces",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "rewind_trace(path, match='strict', normalize=None, redact=None): "
        "replay this recorded trace during the test, or record it live under "
        "--rewind-record. `normalize` drops volatile fields (timestamps, "
        "uuids) from each call's replay identity -- applied at record AND "
        "replay, like passing the same fn to rewind.record()/replay(); "
        "`redact` scrubs recorded payloads before they touch disk.",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Guard against a silent live run: a rewind_trace-marked test that forgets
    the rewind_session fixture would execute every LLM/tool call against the
    real provider while looking like an offline replay. Fail it loudly."""
    marker = item.get_closest_marker("rewind_trace")
    if marker is None:
        return
    fixturenames = getattr(item, "fixturenames", ())
    if "rewind_session" not in fixturenames:
        pytest.fail(
            "@pytest.mark.rewind_trace does nothing without the rewind_session "
            "fixture: add `rewind_session` as a test argument, or the test would "
            "run live instead of replaying its trace.",
            pytrace=False,
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Iterator[None]:
    """Stash the call-phase result so the record fixture's teardown can tell
    whether the test passed -- yield-fixture teardown otherwise runs the same
    way for a pass or a failure."""
    outcome = yield
    if call.when == "call":
        item._rewind_call_passed = outcome.get_result().passed  # type: ignore[attr-defined]


@pytest.fixture
def rewind_session(request: pytest.FixtureRequest) -> Iterator[Session]:
    """The active record/replay session for a rewind_trace-marked test."""
    marker = request.node.get_closest_marker("rewind_trace")
    if marker is None or not marker.args:
        pytest.fail(
            "rewind_session requires @pytest.mark.rewind_trace('<trace path>')"
        )
    path = Path(marker.args[0])
    callspec = getattr(request.node, "callspec", None)
    if callspec is not None and getattr(callspec, "id", None):
        # Parametrized test: give each param its OWN trace so they don't clobber
        # one shared file (last-writer-wins under --rewind-record, then all but
        # the last param diverge on replay). e.g. flight.rewind -> flight[us].rewind
        safe = _safe_param_id(str(callspec.id))
        path = path.with_name(f"{path.stem}[{safe}]{path.suffix}")
    if not path.is_absolute():
        path = Path(request.node.path).parent / path

    # Marker kwargs mirror record()/replay(): the SAME normalize fn must run on
    # both sides (it defines each call's replay identity); redact scrubs what
    # is stored (recording, and any live events a future fork-style run adds).
    normalize = marker.kwargs.get("normalize")
    redact = marker.kwargs.get("redact")

    if request.config.getoption("--rewind-record"):
        # Record into a sibling temp file and promote it atomically only if the
        # test PASSED: a failed re-record must not clobber a good golden. (A
        # yield-fixture's teardown runs identically for pass or fail, so the
        # outcome is read from the makereport hook above, not control flow.)
        tmp = path.with_name(path.name + ".recording")
        try:
            with record(
                tmp, meta={"pytest": request.node.nodeid},
                redact=redact, normalize=normalize,
            ) as session:
                yield session
        finally:
            passed = getattr(request.node, "_rewind_call_passed", False)
            if passed and tmp.exists():
                os.replace(tmp, path)  # atomic on POSIX and Windows
            else:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass
    else:
        # Manual enter/exit so we can suppress replay()'s unconsumed-events
        # warning when the TEST failed early (e.g. DivergenceError). pytest does
        # not throw the test's exception back into this fixture generator, so
        # replay()'s own body_failed guard can't see the failure and would warn
        # about the (entirely expected) short read on top of the real error.
        cm = replay(
            path, match=marker.kwargs.get("match", "strict"),
            redact=redact, normalize=normalize,
        )
        session = cm.__enter__()
        try:
            yield session
        except BaseException:
            # An exception DID propagate through the fixture: let replay() see it
            # (body_failed=True) so it suppresses the check itself.
            if not cm.__exit__(*sys.exc_info()):
                raise
        else:
            if getattr(request.node, "_rewind_call_passed", True) is False:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UnconsumedEventsWarning)
                    cm.__exit__(None, None, None)
            else:
                cm.__exit__(None, None, None)
