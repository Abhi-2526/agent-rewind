"""The pytest plugin: golden-trace workflow end to end (via pytester)."""

from __future__ import annotations

PLUGIN_ARGS = ("-p", "rewind.pytest_plugin", "-p", "no:cacheprovider")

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
