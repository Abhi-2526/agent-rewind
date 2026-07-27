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

# What a decorated METHOD records in place of its receiver. See `_is_method`.
_RECEIVER_KEY = "__rewind_receiver__"


def _is_method(fn: Callable[..., Any]) -> bool:
    """True when `fn`'s first parameter is a method receiver (`self`/`cls`).

    A decorated method's receiver must NOT go into the recorded request. Replay
    deliberately does not execute the body, so any state the body would have
    mutated never advances -- and if the receiver is part of the payload, that
    frozen state is also part of the NEXT call's fingerprint. The result is that
    replaying the byte-identical program diverges at step 1, blaming the user
    ("the agent code or prompt likely changed") for a difference rewind created.
    Serializing the receiver also drags every instance attribute onto disk,
    api keys included.
    """
    try:
        params = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):  # builtins / C callables expose no signature
        return False
    return bool(params) and params[0] in ("self", "cls")


def _receiver_marker(obj: Any) -> dict[str, str]:
    """A process-stable stand-in for a method receiver: its class name.

    Keeps calls on different CLASSES distinct (so identity matching still
    separates `Planner.step` from `Critic.step` when both are recorded under a
    custom name) while staying identical across runs and immune to state the
    method mutates. `__qualname__` alone, not module-qualified: a class defined
    in a script recorded as `__main__` and replayed via an import would
    otherwise diverge on the module name.
    """
    cls = obj if isinstance(obj, type) else type(obj)
    return {_RECEIVER_KEY: getattr(cls, "__qualname__", type(cls).__name__)}


def _make_wrapper(fn: Callable[..., Any], kind: str, name: str | None) -> Callable[..., Any]:
    call_name: str = name or stable_callable_name(fn)
    bound = _is_method(fn)

    def build_request(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        if bound and args:
            return {"args": [_receiver_marker(args[0]), *args[1:]], "kwargs": kwargs}
        return {"args": list(args), "kwargs": kwargs}

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            request = build_request(args, kwargs)
            return await intercept_async(kind, call_name, request, lambda: fn(*args, **kwargs))

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        request = build_request(args, kwargs)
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
