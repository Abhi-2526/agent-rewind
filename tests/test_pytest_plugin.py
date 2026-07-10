"""The pytest plugin: golden-trace workflow end to end (via pytester)."""

from __future__ import annotations

import importlib.metadata as _md


def _plugin_registered() -> bool:
    """True when rewind is installed and pytest auto-loads it via its entry
    point. In that case forcing `-p rewind.pytest_plugin` would register the
    same module twice ('already registered under a different name')."""
    try:
        eps = _md.entry_points(group="pytest11")
    except TypeError:  # pragma: no cover - Python <3.10 entry_points() API
        eps = _md.entry_points().get("pytest11", [])  # type: ignore[attr-defined]
    return any(ep.name == "rewind" for ep in eps)


# Load the plugin explicitly only when it is NOT already auto-loaded.
PLUGIN_ARGS = (
    ("-p", "no:cacheprovider")
    if _plugin_registered()
    else ("-p", "rewind.pytest_plugin", "-p", "no:cacheprovider")
)

AGENT_TEST = '''
import os
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt):
    if os.environ.get("REWIND_ALLOW_LIVE") != "1":
        raise AssertionError("live call during replay")
    return f"echo:{prompt}"

@pytest.mark.rewind_trace("golden.rewind")
def test_echo(rewind_session):
    assert model("hi") == "echo:hi"
'''


def test_record_then_replay_golden_trace(pytester, monkeypatch):
    pytester.makepyfile(test_agent=AGENT_TEST)

    # 1. No golden trace yet: replay mode cannot start.
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(errors=1)

    # 2. --rewind-record: runs live, writes golden.rewind next to the test.
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    result = pytester.runpytest(*PLUGIN_ARGS, "--rewind-record")
    result.assert_outcomes(passed=1)
    assert (pytester.path / "golden.rewind").exists()

    # 3. Plain run: replays offline -- the live path would raise.
    monkeypatch.delenv("REWIND_ALLOW_LIVE")
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(passed=1)


def test_divergence_fails_the_test(pytester, monkeypatch):
    pytester.makepyfile(test_agent=AGENT_TEST)
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=1)
    monkeypatch.delenv("REWIND_ALLOW_LIVE")

    # The agent's prompt changes: strict replay must fail the test.
    pytester.makepyfile(
        test_agent=AGENT_TEST.replace('model("hi") == "echo:hi"',
                                      'model("bye") == "echo:hi"')
    )
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*DivergenceError*"])


def test_fixture_without_marker_fails(pytester):
    pytester.makepyfile(
        test_agent='''
def test_no_marker(rewind_session):
    pass
'''
    )
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(errors=1)  # fixture failure surfaces as an error
    result.stdout.fnmatch_lines(["*requires @pytest.mark.rewind_trace*"])


def test_marker_without_fixture_fails_loudly(pytester):
    """A rewind_trace-marked test that forgets the rewind_session fixture would
    otherwise run every LLM/tool call LIVE while looking offline. Fail it."""
    pytester.makepyfile(
        test_agent='''
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt):
    return f"echo:{prompt}"

@pytest.mark.rewind_trace("golden.rewind")
def test_forgot_fixture():          # <-- no rewind_session argument
    assert model("hi") == "echo:hi"
'''
    )
    result = pytester.runpytest(*PLUGIN_ARGS)
    # A setup-phase fail surfaces as an error, not a failure -- either way the
    # test does not run live.
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*rewind_session*"])


def test_failed_rerecord_preserves_existing_golden(pytester, monkeypatch):
    """--rewind-record must not destroy a good golden trace when the live
    re-record run fails partway."""
    pytester.makepyfile(test_agent=AGENT_TEST)

    # Record a good golden first.
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=1)
    golden = pytester.path / "golden.rewind"
    good_bytes = golden.read_bytes()
    assert good_bytes

    # Now a re-record run whose body fails after opening the recording.
    pytester.makepyfile(
        test_agent=AGENT_TEST.replace(
            'assert model("hi") == "echo:hi"',
            'model("hi"); raise AssertionError("boom mid-record")',
        )
    )
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(failed=1)

    # The previous good golden must still be intact (not truncated/replaced).
    assert golden.read_bytes() == good_bytes


PARAM_TEST = '''
import os
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt):
    if os.environ.get("REWIND_ALLOW_LIVE") != "1":
        raise AssertionError("live call during replay")
    return f"echo:{prompt}"

@pytest.mark.parametrize("word", ["alpha", "beta", "gamma"])
@pytest.mark.rewind_trace("param.rewind")
def test_param(rewind_session, word):
    assert model(word) == f"echo:{word}"
'''


def test_parametrized_tests_get_distinct_traces(pytester, monkeypatch):
    """Each parametrization must get its OWN trace file; sharing one path means
    last-writer-wins on record and all-but-last diverge on replay."""
    pytester.makepyfile(test_param=PARAM_TEST)
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=3)
    monkeypatch.delenv("REWIND_ALLOW_LIVE")
    # All three params must replay offline from their own traces.
    pytester.runpytest(*PLUGIN_ARGS).assert_outcomes(passed=3)


DIVERGE_REPLAY = '''
import os
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt):
    return f"echo:{prompt}"

@pytest.mark.rewind_trace("golden.rewind")
def test_echo(rewind_session):
    assert model("DIFFERENT") == "echo:DIFFERENT"  # diverges from recorded "hi"
'''


def test_diverging_replay_has_no_spurious_unconsumed_warning(pytester, monkeypatch):
    """A test that fails via DivergenceError on replay must not ALSO emit a
    confusing UnconsumedEventsWarning about the (expected) short read."""
    pytester.makepyfile(test_agent=AGENT_TEST)
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=1)
    monkeypatch.delenv("REWIND_ALLOW_LIVE")
    pytester.makepyfile(test_agent=DIVERGE_REPLAY)
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "UnconsumedEventsWarning" not in out, out
    assert "recorded events" not in out, out


VOLATILE_AGENT_TEST = '''
import os
import time
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt, request_ts):
    if os.environ.get("REWIND_ALLOW_LIVE") != "1":
        raise AssertionError("live call during replay")
    return f"echo:{prompt}"

def _drop_ts(req):
    if isinstance(req, dict) and isinstance(req.get("kwargs"), dict):
        req = {**req, "kwargs": {k: v for k, v in req["kwargs"].items()
                                 if k != "request_ts"}}
    return req

@pytest.mark.rewind_trace("volatile.rewind", normalize=_drop_ts)
def test_volatile(rewind_session):
    # request_ts differs every run: without normalize= this can never replay
    # under strict matching.
    assert model("hi", request_ts=time.time()) == "echo:hi"
'''


def test_marker_normalize_enables_strict_replay_of_volatile_prompt(
    pytester, monkeypatch
):
    """The marker must forward normalize= to record AND replay -- the 0.5.0
    volatile-fields story for plugin users, not just the context-manager API."""
    pytester.makepyfile(test_agent=VOLATILE_AGENT_TEST)

    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=1)

    # Replay: a fresh timestamp is stamped into the request; strict matching
    # passes only because normalize dropped it from the fingerprint on both
    # sides. A live call would raise (env flag removed).
    monkeypatch.delenv("REWIND_ALLOW_LIVE")
    pytester.runpytest(*PLUGIN_ARGS).assert_outcomes(passed=1)

    # Control: the same trace WITHOUT normalize on the replay side must
    # diverge -- proving the marker kwarg is what made it pass.
    pytester.makepyfile(
        test_agent=VOLATILE_AGENT_TEST.replace(", normalize=_drop_ts", "")
    )
    result = pytester.runpytest(*PLUGIN_ARGS)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*DivergenceError*"])


REDACT_AGENT_TEST = '''
import os
import pytest
import rewind

@rewind.llm(name="m")
def model(prompt, api_key):
    if os.environ.get("REWIND_ALLOW_LIVE") != "1":
        raise AssertionError("live call during replay")
    return f"echo:{prompt}"

def _scrub(payload):
    if isinstance(payload, dict) and isinstance(payload.get("kwargs"), dict):
        payload = {**payload,
                   "kwargs": {k: ("<redacted>" if k == "api_key" else v)
                              for k, v in payload["kwargs"].items()}}
    return payload

@pytest.mark.rewind_trace("redacted.rewind", redact=_scrub)
def test_redacted(rewind_session):
    assert model("hi", api_key="sk-SECRET-123") == "echo:hi"
'''


def test_marker_redact_scrubs_recorded_trace(pytester, monkeypatch):
    pytester.makepyfile(test_agent=REDACT_AGENT_TEST)
    monkeypatch.setenv("REWIND_ALLOW_LIVE", "1")
    pytester.runpytest(*PLUGIN_ARGS, "--rewind-record").assert_outcomes(passed=1)

    golden = pytester.path / "redacted.rewind"
    assert "sk-SECRET-123" not in golden.read_text()

    # Redaction never desyncs replay identity: the identical call replays.
    monkeypatch.delenv("REWIND_ALLOW_LIVE")
    pytester.runpytest(*PLUGIN_ARGS).assert_outcomes(passed=1)
