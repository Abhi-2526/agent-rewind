"""Provider auto-patching: capture LLM calls with zero code changes.

`@rewind.llm` is the universal path; these helpers exist for code you
don't own -- frameworks that call the OpenAI SDK internally. Each patch
wraps the SDK's call site with the same `intercept()` primitive the
decorators use, so with no active session it is a zero-overhead
passthrough.

Sync and async entry points are both patched (`Completions.create` and
`AsyncCompletions.create`; `litellm.completion` and `litellm.acompletion`).
Streaming (`stream=True`) is recorded LAZILY: chunks flow to the caller
as they arrive and are recorded as they are consumed. If the agent stops
early, closing the stream aborts the underlying HTTP response (no paying
for unconsumed generation) and the trace contains exactly the chunks the
agent saw -- replay serves that same truncated stream.

Nothing here imports a provider SDK at module import time: the core stays
zero-dependency, and each `patch_*` raises a clear ImportError if the SDK
is missing.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
from typing import Any, AsyncIterator, Callable, Iterable, Iterator

from .session import StreamRecorder, intercept, intercept_async, stream_intercept
from .trace import STREAM_KEY as _STREAM_KEY

_PATCHED_ATTR = "__rewind_patched__"


# -- stream stand-ins -------------------------------------------------------


class ReplayStream:
    """Iterator served in place of a provider stream at replay time.

    Supports the context-manager protocol and `close()` like the SDKs'
    own stream objects.
    """

    def __init__(self, chunks: Iterable[Any]) -> None:
        self._chunks = list(chunks)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._chunks)

    def __enter__(self) -> "ReplayStream":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def close(self) -> None:
        pass


class AsyncReplayStream:
    """Async twin of `ReplayStream`."""

    def __init__(self, chunks: Iterable[Any]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            for c in self._chunks:
                yield c

        return gen()

    async def __aenter__(self) -> "AsyncReplayStream":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def close(self) -> None:
        pass


class RecordingStream:
    """Wraps a live provider stream at record time (lazy, abort-safe).

    Chunks pass through to the caller as they arrive -- nothing is
    consumed eagerly -- and each consumed chunk is recorded. Ending the
    stream (exhaustion, `close()`, `with` exit, an error, or session
    close) finalizes the recorded event with exactly the chunks the
    caller saw. Early `close()` also closes the underlying SDK stream,
    aborting the HTTP response: you stop paying for generation.
    """

    def __init__(
        self, inner: Any, recorder: StreamRecorder, dump: Callable[[Any], Any]
    ) -> None:
        self._inner = inner
        self._it = iter(inner)
        self._recorder = recorder
        self._dump = dump

    def __iter__(self) -> "RecordingStream":
        return self

    def __next__(self) -> Any:
        try:
            chunk = next(self._it)
        except StopIteration:
            self._recorder.finalize()
            raise
        except Exception as e:
            self._recorder.finalize(error=e)
            raise
        self._recorder.add(self._dump(chunk))
        return chunk

    def __enter__(self) -> "RecordingStream":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        self._recorder.finalize(truncated=True)  # no-op if already exhausted
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    def __del__(self) -> None:  # abandoned without close(): keep what was seen
        try:
            self._recorder.finalize(truncated=True)
        except Exception:
            pass


class AsyncRecordingStream:
    """Async twin of `RecordingStream`."""

    def __init__(
        self, inner: Any, recorder: StreamRecorder, dump: Callable[[Any], Any]
    ) -> None:
        self._inner = inner
        self._it = inner.__aiter__()
        self._recorder = recorder
        self._dump = dump

    def __aiter__(self) -> "AsyncRecordingStream":
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self._it.__anext__()
        except StopAsyncIteration:
            self._recorder.finalize()
            raise
        except Exception as e:
            self._recorder.finalize(error=e)
            raise
        self._recorder.add(self._dump(chunk))
        return chunk

    async def __aenter__(self) -> "AsyncRecordingStream":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        await self.close()
        return False

    async def close(self) -> None:
        self._recorder.finalize(truncated=True)
        for attr in ("aclose", "close"):
            fn = getattr(self._inner, attr, None)
            if callable(fn):
                res = fn()
                if inspect.isawaitable(res):
                    await res
                break

    def __del__(self) -> None:
        try:
            self._recorder.finalize(truncated=True)
        except Exception:
            pass


def _dump(obj: Any) -> Any:
    dump = getattr(obj, "model_dump", None)
    return dump() if callable(dump) else obj


def _clean_kwargs(kwargs: dict) -> dict:
    """Drop SDK 'not provided' sentinels (NotGiven/Omit) from the recorded
    request. They carry no information, aren't JSON-able, and their reprs
    would only add noise to fingerprints and diffs."""
    return {
        k: v for k, v in kwargs.items() if type(v).__name__ not in ("NotGiven", "Omit")
    }


def _is_raw_request(kwargs: dict) -> bool:
    """Detect `client.with_raw_response.create(...)` invocations.

    Frameworks like LangChain call the SDK through the raw-response
    wrapper (marked by this header) and then `.parse()` the result
    themselves. The raw HTTP response object is not JSON-able, so we
    record the *parsed* completion and serve a shim back.
    """
    return (kwargs.get("extra_headers") or {}).get(
        "X-Stainless-Raw-Response"
    ) == "true"


class RawResponseShim:
    """Duck-types the SDK's LegacyAPIResponse for replayed raw calls.

    Replay has no real HTTP exchange, so the wire-level surface is
    synthesized from the recorded parsed payload: `.text`/`.content`/
    `.json()` are its JSON serialization, status is 200, and headers
    carry an `x-rewind-replayed` marker. Anything beyond this surface
    raises an AttributeError that names rewind, so a framework touching
    an exotic attribute fails with a diagnosis instead of a mystery.
    """

    def __init__(self, parsed: Any) -> None:
        self._parsed = parsed
        self.status_code = 200
        self.headers: dict = {"x-rewind-replayed": "true"}
        self.url = ""
        self.method = "post"
        self.http_version = "HTTP/1.1"
        self.request_id: str | None = None
        self.retries_taken = 0
        self.is_closed = True

    def parse(self, *, to: Any = None) -> Any:
        return self._parsed

    @property
    def text(self) -> str:
        dump_json = getattr(self._parsed, "model_dump_json", None)
        if callable(dump_json):
            return str(dump_json())
        return json.dumps(self._parsed, default=repr)

    @property
    def content(self) -> bytes:
        return self.text.encode("utf-8")

    def json(self) -> Any:
        dump = getattr(self._parsed, "model_dump", None)
        return dump() if callable(dump) else self._parsed

    def read(self) -> bytes:
        return self.content

    @property
    def elapsed(self) -> Any:
        import datetime

        return datetime.timedelta(0)

    def __getattr__(self, item: str) -> Any:
        raise AttributeError(
            f"RawResponseShim has no attribute {item!r}. This raw response was "
            f"replayed by rewind from a recorded trace: only the parsed payload "
            f"(.parse()) and a synthesized HTTP surface (.text/.content/.json()/"
            f".headers/.status_code/...) are available offline."
        )


# -- type revival -----------------------------------------------------------


def _revive_openai(openai_mod: Any, data: dict) -> Any:
    """Recorded JSON -> openai.types.chat.ChatCompletion (best effort)."""
    try:
        from openai.types.chat import ChatCompletion  # type: ignore

        return ChatCompletion.model_validate(data)
    except Exception:
        return data  # unknown SDK layout: hand back the JSON


def _revive_openai_chunk(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    try:
        from openai.types.chat import ChatCompletionChunk  # type: ignore

        return ChatCompletionChunk.model_validate(data)
    except Exception:
        return data


def _revive_litellm(litellm_mod: Any, data: dict) -> Any:
    """Recorded JSON -> litellm.ModelResponse (best effort)."""
    try:
        return litellm_mod.ModelResponse.model_validate(data)
    except Exception:
        try:
            return litellm_mod.ModelResponse(**data)
        except Exception:
            return data


def _revive_litellm_chunk(litellm_mod: Any, data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    for cls_name in ("ModelResponseStream", "ModelResponse"):
        cls = getattr(litellm_mod, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.model_validate(data)
        except Exception:
            continue
    return data


def _is_stream_result(result: Any) -> bool:
    return isinstance(result, dict) and _STREAM_KEY in result


# -- openai -----------------------------------------------------------------


def patch_openai() -> Callable[[], None]:
    """Intercept `openai` (>=1.x) chat completions. Returns an unpatch().

    Patches `Completions.create` and `AsyncCompletions.create` at the
    class level, so every client instance -- sync or async, including
    ones constructed inside a framework -- is captured. `stream=True`
    calls are recorded as their chunk sequence and replayed as a fake
    stream of revived `ChatCompletionChunk` objects.
    """
    try:
        import openai  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_openai() requires the `openai` package") from e

    undos: list[Callable[[], None]] = []
    completions_mod = openai.resources.chat.completions
    event_name = "openai.chat.completions.create"

    target = completions_mod.Completions
    original = target.create
    if not getattr(original, _PATCHED_ATTR, False):

        @functools.wraps(original)
        def patched_create(self: Any, *args: Any, **kwargs: Any) -> Any:
            request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
            raw = _is_raw_request(kwargs)
            if kwargs.get("stream"):
                handled = stream_intercept("llm", event_name, request)
                if handled is None:  # no session: fully transparent passthrough
                    return original(self, *args, **kwargs)
                tag, payload = handled
                if tag == "replay":
                    stream: Any = ReplayStream(
                        _revive_openai_chunk(c) for c in payload[_STREAM_KEY]
                    )
                else:  # record live, lazily: chunks recorded as consumed
                    try:
                        res = original(self, *args, **kwargs)
                    except Exception as e:
                        payload.finalize(error=e)
                        raise
                    if raw:
                        res = res.parse()
                    stream = RecordingStream(res, payload, _dump)
                return RawResponseShim(stream) if raw else stream
            if raw:
                # LangChain-style: caller wants the raw wrapper and parses it.
                box: list[Any] = []

                def live_raw() -> Any:
                    r = original(self, *args, **kwargs)
                    box.append(r)
                    return _dump(r.parse())

                result = intercept("llm", event_name, request, live_raw)
                if box:  # live/record: hand back the genuine raw response
                    return box[0]
                if isinstance(result, dict):
                    result = _revive_openai(openai, result)
                return RawResponseShim(result)
            result = intercept(
                "llm", event_name, request, lambda: original(self, *args, **kwargs)
            )
            # Replay serves recorded JSON; live calls return SDK objects.
            # Revive dicts back into the SDK type so calling code (frameworks
            # doing `resp.choices[0].message`) sees the same shape either way.
            if isinstance(result, dict):
                result = _revive_openai(openai, result)
            return result

        setattr(patched_create, _PATCHED_ATTR, True)
        target.create = patched_create
        undos.append(lambda: setattr(target, "create", original))

    atarget = getattr(completions_mod, "AsyncCompletions", None)
    if atarget is not None:
        aoriginal = atarget.create
        if not getattr(aoriginal, _PATCHED_ATTR, False):

            @functools.wraps(aoriginal)
            async def patched_acreate(self: Any, *args: Any, **kwargs: Any) -> Any:
                request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
                raw = _is_raw_request(kwargs)
                if kwargs.get("stream"):
                    handled = stream_intercept("llm", event_name, request)
                    if handled is None:
                        return await aoriginal(self, *args, **kwargs)
                    tag, payload = handled
                    if tag == "replay":
                        stream: Any = AsyncReplayStream(
                            _revive_openai_chunk(c) for c in payload[_STREAM_KEY]
                        )
                    else:
                        try:
                            res = await aoriginal(self, *args, **kwargs)
                        except Exception as e:
                            payload.finalize(error=e)
                            raise
                        if raw:
                            res = res.parse()
                        stream = AsyncRecordingStream(res, payload, _dump)
                    return RawResponseShim(stream) if raw else stream
                if raw:
                    box: list[Any] = []

                    async def live_raw() -> Any:
                        r = await aoriginal(self, *args, **kwargs)
                        box.append(r)
                        return _dump(r.parse())

                    result = await intercept_async("llm", event_name, request, live_raw)
                    if box:
                        return box[0]
                    if isinstance(result, dict):
                        result = _revive_openai(openai, result)
                    return RawResponseShim(result)
                result = await intercept_async(
                    "llm", event_name, request, lambda: aoriginal(self, *args, **kwargs)
                )
                if isinstance(result, dict):
                    result = _revive_openai(openai, result)
                return result

            setattr(patched_acreate, _PATCHED_ATTR, True)
            atarget.create = patched_acreate
            undos.append(lambda: setattr(atarget, "create", aoriginal))

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- litellm ------------------------------------------------------------------


def patch_litellm() -> Callable[[], None]:
    """Intercept `litellm.completion` and `litellm.acompletion`.

    Returns an unpatch(). `stream=True` is recorded as the chunk sequence
    and replayed as a fake stream of revived chunk objects.
    """
    try:
        import litellm  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_litellm() requires the `litellm` package") from e

    undos: list[Callable[[], None]] = []

    original = litellm.completion
    if not getattr(original, _PATCHED_ATTR, False):

        @functools.wraps(original)
        def patched_completion(*args: Any, **kwargs: Any) -> Any:
            request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
            if kwargs.get("stream"):
                handled = stream_intercept("llm", "litellm.completion", request)
                if handled is None:
                    return original(*args, **kwargs)
                tag, payload = handled
                if tag == "replay":
                    return ReplayStream(
                        _revive_litellm_chunk(litellm, c) for c in payload[_STREAM_KEY]
                    )
                try:
                    res = original(*args, **kwargs)
                except Exception as e:
                    payload.finalize(error=e)
                    raise
                return RecordingStream(res, payload, _dump)
            result = intercept(
                "llm", "litellm.completion", request, lambda: original(*args, **kwargs)
            )
            if isinstance(result, dict):  # served from trace: revive the SDK type
                result = _revive_litellm(litellm, result)
            return result

        setattr(patched_completion, _PATCHED_ATTR, True)
        litellm.completion = patched_completion
        undos.append(lambda: setattr(litellm, "completion", original))

    aoriginal = getattr(litellm, "acompletion", None)
    if aoriginal is not None and not getattr(aoriginal, _PATCHED_ATTR, False):

        @functools.wraps(aoriginal)
        async def patched_acompletion(*args: Any, **kwargs: Any) -> Any:
            request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
            if kwargs.get("stream"):
                handled = stream_intercept("llm", "litellm.acompletion", request)
                if handled is None:
                    return await aoriginal(*args, **kwargs)
                tag, payload = handled
                if tag == "replay":
                    return AsyncReplayStream(
                        _revive_litellm_chunk(litellm, c) for c in payload[_STREAM_KEY]
                    )
                try:
                    res = await aoriginal(*args, **kwargs)
                except Exception as e:
                    payload.finalize(error=e)
                    raise
                return AsyncRecordingStream(res, payload, _dump)
            result = await intercept_async(
                "llm", "litellm.acompletion", request, lambda: aoriginal(*args, **kwargs)
            )
            if isinstance(result, dict):
                result = _revive_litellm(litellm, result)
            return result

        setattr(patched_acompletion, _PATCHED_ATTR, True)
        litellm.acompletion = patched_acompletion
        undos.append(lambda: setattr(litellm, "acompletion", aoriginal))

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


_PATCHERS: dict[str, Callable[[], Callable[[], None]]] = {
    "openai": patch_openai,
    "litellm": patch_litellm,
}


def auto_patch(*providers: str) -> Callable[[], None]:
    """Patch the named providers (default: every one that is installed).

    Explicitly named providers raise ImportError when missing; the
    no-argument form silently skips SDKs that aren't installed. Returns a
    single unpatch() restoring everything this call changed.
    """
    names = providers or tuple(_PATCHERS)
    undos: list[Callable[[], None]] = []
    for n in names:
        if n not in _PATCHERS:
            raise ValueError(f"unknown provider {n!r}; known: {sorted(_PATCHERS)}")
        try:
            undos.append(_PATCHERS[n]())
        except ImportError:
            if providers:  # explicitly requested -> fail loudly
                raise

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


@contextlib.contextmanager
def patched(*providers: str) -> Iterator[None]:
    """Context-managed `auto_patch`: patch on entry, restore on exit."""
    unpatch = auto_patch(*providers)
    try:
        yield
    finally:
        unpatch()
