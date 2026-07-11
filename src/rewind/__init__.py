"""rewind: record, replay, and time-travel-debug LLM agent runs.

    import rewind

    @rewind.llm
    def call_model(**req): ...

    @rewind.tool
    def search(query: str): ...

    with rewind.record("run.rewind"):
        agent.run(task)                     # live, captured

    with rewind.replay("run.rewind"):
        agent.run(task)                     # offline, deterministic, $0

    with rewind.fork("run.rewind", at=23):
        agent.run(task)                     # history to step 22, live after
"""

from .accounting import (
    DEFAULT_PRICES,
    Accounting,
    ModelPrice,
    ModelUsage,
    account,
)
from .decorators import llm, memory, tool
from .integrations import (
    PatchGapWarning,
    ReviveFallbackWarning,
    auto_patch,
    patch_anthropic,
    patch_cohere,
    patch_fireworks,
    patch_gemini,
    patch_groq,
    patch_litellm,
    patch_mcp,
    patch_mistral,
    patch_openai,
    patch_thread_pool,
    patch_together,
)
from .diff import DiffEntry, TraceDiff, diff_traces, render_text
from .errors import (
    DivergenceError,
    LiveCallDuringReplay,
    ReplayedError,
    RewindError,
    ScriptExhausted,
    TraceFormatError,
)
from .matching import (
    FuzzyMatcher,
    FuzzyMatchWarning,
    Matcher,
    OrderedMatcher,
    ParallelMatcher,
    ReplayDriftWarning,
    StrictMatcher,
)
from .mock import NeverCalled, ScriptedLLM
from .similarity import lexical_similarity, set_similarity, use_embedding_similarity
from .session import (
    Session,
    ThreadlessCallWarning,
    UnconsumedEventsWarning,
    current_session,
    fork,
    record,
    replay,
)
from .trace import Event, LossySerializationWarning, Trace

__version__ = "0.7.0"

__all__ = [
    "record",
    "replay",
    "fork",
    "tool",
    "llm",
    "memory",
    "auto_patch",
    "patch_openai",
    "patch_litellm",
    "patch_anthropic",
    "patch_cohere",
    "patch_fireworks",
    "patch_gemini",
    "patch_groq",
    "patch_mcp",
    "patch_mistral",
    "patch_thread_pool",
    "patch_together",
    "Trace",
    "Event",
    "Session",
    "current_session",
    "ScriptedLLM",
    "NeverCalled",
    "diff_traces",
    "TraceDiff",
    "DiffEntry",
    "render_text",
    "set_similarity",
    "lexical_similarity",
    "use_embedding_similarity",
    "account",
    "Accounting",
    "ModelUsage",
    "ModelPrice",
    "DEFAULT_PRICES",
    "Matcher",
    "StrictMatcher",
    "OrderedMatcher",
    "FuzzyMatcher",
    "ParallelMatcher",
    "FuzzyMatchWarning",
    "RewindError",
    "DivergenceError",
    "ReplayedError",
    "TraceFormatError",
    "ScriptExhausted",
    "LiveCallDuringReplay",
    "LossySerializationWarning",
    "PatchGapWarning",
    "ReviveFallbackWarning",
    "ReplayDriftWarning",
    "ThreadlessCallWarning",
    "UnconsumedEventsWarning",
    "__version__",
]
