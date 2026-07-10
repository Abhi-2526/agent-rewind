"""User-facing interception decorators.

`@rewind.tool` and `@rewind.llm` are the universal integration path: wrap
any callable whose calls should be captured/replayed. SDK monkeypatches
(OpenAI, LiteLLM hooks, MCP proxy) are conveniences layered on the same
`intercept()` primitive.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, TypeVar, overload

from .session import intercept, intercept_async
from .trace import stable_callable_name

F = TypeVar("F", bound=Callable[..., Any])


def _make_wrapper(fn: Callable[..., Any], kind: str, name: str | None) -> Callable[..., Any]:
    call_name: str = name or stable_callable_name(fn)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            request = {"args": list(args), "kwargs": kwargs}
            return await intercept_async(kind, call_name, request, lambda: fn(*args, **kwargs))

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        request = {"args": list(args), "kwargs": kwargs}
        return intercept(kind, call_name, request, lambda: fn(*args, **kwargs))

    return wrapper


@overload
def tool(fn: F) -> F: ...
@overload
def tool(*, name: str | None = None) -> Callable[[F], F]: ...


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Mark a side-effecting function for record/replay.

        @rewind.tool
        def search(query: str) -> dict: ...

    On record: the function runs and its result is captured.
    On replay: the function is NOT executed; the recorded result is served.
    """
    if fn is not None:
        return _make_wrapper(fn, "tool", name)
    return lambda f: _make_wrapper(f, "tool", name)


@overload
def llm(fn: F) -> F: ...
@overload
def llm(*, name: str | None = None) -> Callable[[F], F]: ...


def llm(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Same as `tool`, but tagged as an LLM call for tooling/analytics/diffing."""
    if fn is not None:
        return _make_wrapper(fn, "llm", name)
    return lambda f: _make_wrapper(f, "llm", name)


@overload
def memory(fn: F) -> F: ...
@overload
def memory(*, name: str | None = None) -> Callable[[F], F]: ...


def memory(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Same as `tool`, but tagged as an external-memory read.

    Wrap vector-store queries, Redis gets, or any read of state that can
    change between record and replay. In-process memory (message history,
    scratchpads) needs no wrapping: it is deterministic given the same llm
    and tool responses. Tagging retrieval separately lets `rewind stats`
    and `rewind diff` distinguish "the model answered differently" from
    "retrieval returned different context" -- usually THE question when
    debugging RAG agents.
    """
    if fn is not None:
        return _make_wrapper(fn, "memory", name)
    return lambda f: _make_wrapper(f, "memory", name)
