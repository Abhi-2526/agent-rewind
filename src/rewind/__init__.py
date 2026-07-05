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

from .decorators import llm, memory, tool
from .integrations import auto_patch, patch_litellm, patch_openai
from .diff import DiffEntry, TraceDiff, diff_traces, render_text
from .errors import (
    DivergenceError,
    LiveCallDuringReplay,
    ReplayedError,
    RewindError,
    ScriptExhausted,
    TraceFormatError,
)
from .matching import FuzzyMatchWarning, ReplayDriftWarning
from .mock import NeverCalled, ScriptedLLM
from .similarity import lexical_similarity, set_similarity, use_embedding_similarity
from .session import (
    Session,
    UnconsumedEventsWarning,
    current_session,
    fork,
    record,
    replay,
)
from .trace import Event, LossySerializationWarning, Trace

__version__ = "0.4.0"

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
    "FuzzyMatchWarning",
    "RewindError",
    "DivergenceError",
    "ReplayedError",
    "TraceFormatError",
    "ScriptExhausted",
    "LiveCallDuringReplay",
    "LossySerializationWarning",
    "ReplayDriftWarning",
    "UnconsumedEventsWarning",
    "__version__",
]
