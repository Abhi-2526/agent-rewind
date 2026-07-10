"""Fuzzy matching: approximate replay for refactored agents."""

from __future__ import annotations

import pytest

import rewind
from rewind.matching import FuzzyMatchWarning
from rewind.mock import NeverCalled
from rewind.similarity import lexical_similarity

from conftest import Backend, make_agent


@pytest.fixture
def recorded(trace_path):
    backend = Backend(rewind.ScriptedLLM(["TOOL:weather in paris", "FINAL:sunny, 24C"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("what is the weather in paris today")
    return trace_path


def test_fuzzy_serves_similar_prompt(recorded):
    """A lightly reworded prompt should still replay -- strict would refuse."""
    backend = Backend(NeverCalled())
    agent = make_agent(backend)

    with pytest.raises(rewind.DivergenceError):
        with rewind.replay(recorded, match="strict"):
            agent("what is the weather in paris right now")

    with pytest.warns(FuzzyMatchWarning, match="approximate"):
        with rewind.replay(recorded, match="fuzzy"):
            result = agent("what is the weather in paris right now")
    assert result["final"] == "FINAL:sunny, 24C"


def test_fuzzy_rejects_unrelated_prompt(recorded):
    backend = Backend(NeverCalled())
    agent = make_agent(backend)
    with pytest.raises(rewind.DivergenceError, match="similar enough"):
        with rewind.replay(recorded, match="fuzzy"):
            agent("explain quantum entanglement in haiku form")


def test_fuzzy_never_crosses_kind_or_name(trace_path):
    """Similarity must not excuse serving an llm response to a tool call."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:sunny, 24C"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("what is the weather in paris today")
    # Trace holds exactly one llm event. A tool call with an extremely
    # similar payload must still diverge -- kind is a hard boundary.

    @rewind.tool(name="agent.search")
    def search(query: str):
        raise AssertionError("must not go live")

    with pytest.raises(rewind.DivergenceError):
        with rewind.replay(trace_path, match="fuzzy"):
            search("what is the weather in paris today")


def test_fuzzy_skips_ahead_and_warns(trace_path):
    """Agent dropped one llm round after a refactor: fuzzy jumps the gap."""
    backend = Backend(
        rewind.ScriptedLLM(["TOOL:alpha", "TOOL:beta", "FINAL:done"])
    )
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("task")
    # events: 0 llm, 1 tool(alpha), 2 llm, 3 tool(beta), 4 llm

    @rewind.llm(name="agent.llm")
    def call_llm(**req):
        raise AssertionError("must not go live")

    @rewind.tool(name="agent.search")
    def search(query: str):
        raise AssertionError("must not go live")

    with pytest.warns(FuzzyMatchWarning, match="skipped"):
        with rewind.replay(trace_path, match="fuzzy") as session:
            call_llm(prompt="task")           # step 0
            search("alpha")                    # step 1
            # refactored agent skips the second llm round entirely and
            # calls the beta tool directly -> fuzzy jumps steps 2..2
            search("beta")                     # served from step 3
    assert session.cursor == 4


def test_fuzzy_never_goes_backwards(trace_path):
    """A consumed event cannot answer a second, later call."""
    backend = Backend(rewind.ScriptedLLM(["FINAL:sunny, 24C"]))
    agent = make_agent(backend)
    with rewind.record(trace_path):
        agent("what is the weather in paris today")
    # Trace holds exactly one llm event.

    @rewind.llm(name="agent.llm")
    def call_llm(**req):
        raise AssertionError("must not go live")

    with pytest.warns(FuzzyMatchWarning):
        with pytest.raises(rewind.DivergenceError):
            with rewind.replay(trace_path, match="fuzzy"):
                # Consumes step 0 via an approximate match...
                call_llm(prompt="what is the weather in paris right now")
                # ...then asks again: step 0 is spent, and replay never
                # rewinds to re-serve it.
                call_llm(prompt="what is the weather in paris right now")


def test_lexical_similarity_sanity():
    assert lexical_similarity("abc", "abc") == 1.0
    close = lexical_similarity(
        {"prompt": "weather in paris today"}, {"prompt": "weather in paris now"}
    )
    far = lexical_similarity(
        {"prompt": "weather in paris today"}, {"prompt": "quantum haiku entanglement"}
    )
    assert far < 0.6 < close
    assert 0.0 <= far and close <= 1.0


def test_custom_similarity_backend_is_used(recorded):
    calls = []

    def spy(a, b):
        calls.append((a, b))
        return 0.0  # nothing is ever similar

    rewind.set_similarity(spy)
    try:
        backend = Backend(NeverCalled())
        agent = make_agent(backend)
        with pytest.raises(rewind.DivergenceError):
            with rewind.replay(recorded, match="fuzzy"):
                agent("what is the weather in paris right now")
        assert calls, "custom similarity backend was never consulted"
    finally:
        rewind.set_similarity(lexical_similarity)


def test_fuzzy_threshold_validation():
    from rewind.matching import FuzzyMatcher

    with pytest.raises(ValueError):
        FuzzyMatcher(threshold=0.0)
    with pytest.raises(ValueError):
        FuzzyMatcher(threshold=1.5)


# -- configured matcher instances (public API) ------------------------------


def test_matcher_classes_are_exported():
    """The strategy classes are public API, importable from rewind itself."""
    for name in ("Matcher", "StrictMatcher", "OrderedMatcher", "FuzzyMatcher",
                 "ParallelMatcher"):
        assert hasattr(rewind, name), f"rewind.{name} missing"
        assert name in rewind.__all__


def test_replay_accepts_configured_matcher_instance(recorded):
    """match= takes a Matcher instance, so the fuzzy threshold is tunable."""
    from rewind import FuzzyMatcher

    backend = Backend(NeverCalled())
    agent = make_agent(backend)

    # A reworded prompt that the default threshold (0.6) would accept...
    with pytest.raises(rewind.DivergenceError, match="similar enough"):
        with rewind.replay(recorded, match=FuzzyMatcher(threshold=0.99)):
            agent("what is the weather in paris right now")

    # ...still replays when the caller explicitly relaxes the threshold.
    with pytest.warns(FuzzyMatchWarning):
        with rewind.replay(recorded, match=FuzzyMatcher(threshold=0.3)):
            result = agent("weather, paris, today, please")
    assert result["final"] == "FINAL:sunny, 24C"


def test_fork_accepts_configured_matcher_instance(recorded):
    from rewind import FuzzyMatcher

    backend = Backend(NeverCalled())
    agent = make_agent(backend)
    with pytest.warns(FuzzyMatchWarning):
        with rewind.fork(recorded, at=3, match=FuzzyMatcher(threshold=0.3)):
            result = agent("weather, paris, today, please")
    assert result["final"] == "FINAL:sunny, 24C"


def test_replay_rejects_matcher_class_passed_instead_of_instance():
    """Passing the class (StrictMatcher) instead of an instance must fail
    with a clear error, not a cryptic TypeError deep inside replay."""
    import pytest as _pytest

    from rewind import StrictMatcher
    from rewind.matching import get_matcher

    with _pytest.raises(TypeError, match="instance"):
        get_matcher(StrictMatcher)  # forgot the ()


def test_require_full_consumption_fails_on_fuzzy_skip(trace_path):
    """require_full_consumption promises 'the whole trace replayed'. A fuzzy
    match that SKIPS past a recorded event advances the cursor without serving
    it -- the gate must fail on the served count, not pass on cursor progress."""
    import warnings as _warnings

    @rewind.llm(name="llm")
    def call(prompt):
        return f"resp:{prompt}"

    with rewind.record(trace_path):
        call("the weather in san francisco today please")
        call("unrelated middle step about database schemas and referential integrity")
        call("the weather in san francisco tomorrow please")

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FuzzyMatchWarning)
        with pytest.raises(AssertionError, match="never served"):
            with rewind.replay(trace_path, match="fuzzy", require_full_consumption=True):
                call("the weather in san francisco today please")
                call("the weather in san francisco tomorrow please")  # skips event 1

    # Serving everything (in order) still satisfies the gate under fuzzy.
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FuzzyMatchWarning)
        with rewind.replay(trace_path, match="fuzzy", require_full_consumption=True):
            call("the weather in san francisco today please")
            call("unrelated middle step about database schemas and referential integrity")
            call("the weather in san francisco tomorrow please")
