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
import contextvars
import dataclasses
import functools
import inspect
import json
import threading
import warnings
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Iterator

from .errors import DivergenceError, make_replayed_error
from .session import (
    StreamRecorder,
    _provider_depth,
    current_session,
    stream_intercept,
)
from .session import intercept as _intercept
from .session import intercept_async as _intercept_async
from .trace import STREAM_ERROR_KEY as _STREAM_ERROR_KEY
from .trace import STREAM_KEY as _STREAM_KEY
from .trace import STREAM_STEP_KEY as _STREAM_STEP_KEY
from .trace import LossySerializationWarning


# Every interception in this module is a PROVIDER-SDK call, so route through
# the re-entrancy guard: if a patched provider internally calls another patched
# provider (e.g. litellm.completion -> the OpenAI SDK), only the outer call is
# recorded. Decorators (rewind.decorators) call session.intercept directly and
# are intentionally NOT guarded.
def intercept(kind: str, name: str, request: Any, live_fn: Callable[[], Any]) -> Any:
    return _intercept(kind, name, request, live_fn, provider=True)


async def intercept_async(
    kind: str, name: str, request: Any, live_fn: Callable[[], Awaitable[Any]]
) -> Any:
    return await _intercept_async(kind, name, request, live_fn, provider=True)

_PATCHED_ATTR = "__rewind_patched__"


class PatchGapWarning(UserWarning):
    """patch_*() could not hook an SDK surface it expected, or detected at
    patch time that replay revival would degrade.

    rewind necessarily reaches into SDK internals (class methods, the
    instance-attribute `create` the streaming wrapper sets, private
    `construct_type` parsers). Those move between SDK releases. Every affected
    call site already degrades LOUDLY when they do (pass-through warnings,
    ReviveFallbackWarning) -- this warning surfaces the same information at
    `patch_*()` time, so a moved SDK is discovered before a run, not during
    one. Fires once per gap per process."""


_PATCH_GAP_WARNED: set[str] = set()


def _warn_patch_gap(label: str, detail: str) -> None:
    if label in _PATCH_GAP_WARNED:
        return
    _PATCH_GAP_WARNED.add(label)
    warnings.warn(f"rewind: {detail}", PatchGapWarning, stacklevel=4)


def _check_revival_canary(provider: str, models_module: str) -> None:
    """Warn at PATCH time when the SDK's lenient parser -- which replay revival
    depends on -- is unimportable, instead of surprising the user with dict
    responses (ReviveFallbackWarning) at first replay."""
    import importlib

    try:
        mod = importlib.import_module(models_module)
        ok = callable(getattr(mod, "construct_type", None))
    except Exception:
        ok = False
    if not ok:
        _warn_patch_gap(
            f"{provider}:construct_type",
            f"{models_module}.construct_type is unavailable in the installed "
            f"{provider} SDK; recording works, but replayed responses will "
            f"degrade to plain dicts (a ReviveFallbackWarning will fire). "
            f"The SDK's internals moved -- check for a newer rewind release.",
        )

# Overlapping consumers (two libraries, or a framework and a test) may each
# call patch_openai()/patch_litellm() around a shared target. Track a refcount
# per (target, attribute) so the ORIGINAL is restored only when the LAST
# consumer unpatches -- otherwise the first unpatch() would rip interception
# out from under everyone still recording/replaying. Keyed by id(target); the
# target object is held alive in the state dict while patched, so the id stays
# valid for the lifetime of the entry. All bookkeeping happens under
# _PATCH_LOCK: two threads patching the same target concurrently must not both
# capture "the original" (the second would capture the first's wrapper,
# double-wrapping and leaking it after unpatch).
_PATCH_REFCOUNTS: dict[tuple[int, str], dict[str, Any]] = {}
_PATCH_LOCK = threading.Lock()


def _install_patch(
    target: Any, attr: str, build_wrapper: Callable[[Any], Any]
) -> Callable[[], None]:
    """Install a wrapper on ``target.attr`` with reference counting.

    The first consumer captures the original, builds the wrapper via
    ``build_wrapper(original)``, and installs it. Overlapping consumers just
    bump the refcount (the wrapper -- and the original it closed over -- is
    built exactly once). The returned uninstaller decrements the count and
    restores the original only at zero; calling one uninstaller more than once
    is a safe no-op, so it never double-decrements on behalf of its consumer.
    Thread-safe: install and uninstall serialize on a module lock.
    """
    key = (id(target), attr)
    with _PATCH_LOCK:
        state = _PATCH_REFCOUNTS.get(key)
        if state is None:
            original = getattr(target, attr)
            wrapper = build_wrapper(original)
            setattr(wrapper, _PATCHED_ATTR, True)
            setattr(target, attr, wrapper)
            state = _PATCH_REFCOUNTS[key] = {
                "count": 0,
                "original": original,
                "target": target,
                "attr": attr,
            }
        state["count"] += 1

    done = False

    def uninstall() -> None:
        nonlocal done
        with _PATCH_LOCK:
            if done:  # this consumer already released its reference
                return
            done = True
            st = _PATCH_REFCOUNTS.get(key)
            if st is None:  # fully restored already (shouldn't happen while we hold a ref)
                return
            st["count"] -= 1
            if st["count"] <= 0:
                setattr(st["target"], st["attr"], st["original"])
                _PATCH_REFCOUNTS.pop(key, None)

    return uninstall


def _stream_chunks(payload: Any, event_name: str) -> Any:
    """Pull the recorded chunk list from a replayed stream event.

    Under a drift-tolerant matcher (`ordered`/`fuzzy`), a `stream=True` call
    can be served a recording of a NON-streaming call at the same position
    (same name). Indexing the stream key blindly would raise a bare
    KeyError; instead explain the stream/non-stream mismatch.
    """
    if not isinstance(payload, dict) or _STREAM_KEY not in payload:
        raise DivergenceError(
            step=-1,
            reason=(
                f"replay served a non-streaming recording for a stream=True "
                f"{event_name!r} call. The recorded step at this position was "
                f"not a stream; re-record with stream=True, or use match='strict' "
                f"so the stream/non-stream drift is caught as divergence."
            ),
        )
    return payload[_STREAM_KEY]


def _stream_error(payload: Any) -> dict[str, Any] | None:
    """The recorded mid-stream error marker for a replayed stream, if the stream
    raised after yielding chunks (else None). Fed to ReplayStream so it re-raises
    at the same point the agent originally hit it."""
    if isinstance(payload, dict):
        err = payload.get(_STREAM_ERROR_KEY)
        if isinstance(err, dict):
            return err
    return None


def _stream_step(payload: Any) -> int:
    """The recorded event's seq, tagged onto the served payload by
    Session.handle_stream. -1 for payloads that never went through a session
    (unit-constructed streams) -- the error still replays, just without a step."""
    if isinstance(payload, dict):
        step = payload.get(_STREAM_STEP_KEY)
        if isinstance(step, int) and not isinstance(step, bool):
            return step
    return -1


# -- stream stand-ins -------------------------------------------------------


class _StreamResponseProxy:
    """The `.response` the SDK's ChatCompletionStream reads off its raw stream.

    Real streams expose the underlying httpx response so the helper can
    `.close()` it (abort the HTTP body) on early exit. Our stand-ins have no
    HTTP response, so this proxy forwards `close()` to the stand-in's own
    close -- which finalizes the recorder (truncated) and aborts the inner
    live stream at record time, and is a no-op at replay."""

    def __init__(self, close: Callable[[], None]) -> None:
        self._close = close

    def close(self) -> None:
        self._close()


class _AsyncStreamResponseProxy:
    """Async twin: the SDK calls `await response.aclose()`."""

    def __init__(self, close: Callable[[], Any]) -> None:
        self._close = close

    async def aclose(self) -> None:
        res = self._close()
        if inspect.isawaitable(res):
            await res

    def close(self) -> None:  # some paths call the sync variant
        res = self._close()
        close = getattr(res, "close", None)  # a coroutine: cancel it cleanly
        if callable(close):
            close()


class ReplayStream:
    """Iterator served in place of a provider stream at replay time.

    Supports the context-manager protocol and `close()` like the SDKs'
    own stream objects.
    """

    def __init__(
        self, chunks: Iterable[Any], error: dict[str, Any] | None = None, step: int = -1
    ) -> None:
        self._chunks = list(chunks)
        self._error = error
        self._step = step
        self._i = 0

    def __iter__(self) -> "ReplayStream":
        # Return self (a stateful iterator), not a fresh generator: some SDK
        # stream wrappers hold the object and call `__next__` on it directly
        # rather than re-deriving an iterator.
        return self

    def __next__(self) -> Any:
        if self._i < len(self._chunks):
            c = self._chunks[self._i]
            self._i += 1
            return c
        if self._error is not None:
            # The recorded stream raised mid-iteration; reproduce it here, after
            # the same chunks the agent originally consumed. Raise once, via
            # make_replayed_error so the instance is catchable AS the original
            # provider class -- an agent's `except APIError:` recovery around
            # stream iteration must reproduce offline, exactly like non-stream
            # errors served from Event.error.
            err, self._error = self._error, None
            raise make_replayed_error(err, self._step)
        raise StopIteration

    def __enter__(self) -> "ReplayStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    def close(self) -> None:
        pass

    @property
    def response(self) -> _StreamResponseProxy:
        return _StreamResponseProxy(self.close)


class AsyncReplayStream:
    """Async twin of `ReplayStream`."""

    def __init__(
        self, chunks: Iterable[Any], error: dict[str, Any] | None = None, step: int = -1
    ) -> None:
        self._chunks = list(chunks)
        self._error = error
        self._step = step
        self._i = 0

    def __aiter__(self) -> "AsyncReplayStream":
        # Self-iterator (see ReplayStream.__iter__): SDK stream wrappers may call
        # `__anext__` on the object directly instead of via `__aiter__`.
        return self

    async def __anext__(self) -> Any:
        if self._i < len(self._chunks):
            c = self._chunks[self._i]
            self._i += 1
            return c
        if self._error is not None:
            # See ReplayStream.__next__: raise once, catchable as the original.
            err, self._error = self._error, None
            raise make_replayed_error(err, self._step)
        raise StopAsyncIteration

    async def __aenter__(self) -> "AsyncReplayStream":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        pass

    async def close(self) -> None:
        pass

    @property
    def response(self) -> _AsyncStreamResponseProxy:
        return _AsyncStreamResponseProxy(self.close)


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

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._recorder.finalize(truncated=True)  # no-op if already exhausted
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    @property
    def response(self) -> _StreamResponseProxy:
        # The SDK stream helper reads raw_stream.response and closes it on
        # early exit; route that to our finalize-and-abort close.
        return _StreamResponseProxy(self.close)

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

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        self._recorder.finalize(truncated=True)
        for attr in ("aclose", "close"):
            fn = getattr(self._inner, attr, None)
            if callable(fn):
                res = fn()
                if inspect.isawaitable(res):
                    await res
                break

    @property
    def response(self) -> _AsyncStreamResponseProxy:
        return _AsyncStreamResponseProxy(self.close)

    def __del__(self) -> None:
        try:
            self._recorder.finalize(truncated=True)
        except Exception:
            pass


def _dump(obj: Any) -> Any:
    dump = getattr(obj, "model_dump", None)
    return dump() if callable(dump) else obj


def _dump_chunk(obj: Any) -> Any:
    """Serialize a STREAM CHUNK preserving its sparse set-fields.

    Streaming SDKs accumulate deltas using pydantic's model_fields_set /
    exclude_unset semantics: e.g. an arguments-only tool-call delta must revive
    with ONLY {index, function} marked "set". A full model_dump() marks every
    field set, so the revived chunk re-injects type=None/id=None and corrupts
    the accumulator (OpenAI's ChatCompletionStream asserts new_tool.type ==
    "function"). exclude_unset keeps the round-trip faithful to what the SDK
    actually emitted, so `.stream()`/`get_final_completion()` replay correctly."""
    dump = getattr(obj, "model_dump", None)
    if not callable(dump):
        return obj
    try:
        return dump(mode="json", exclude_unset=True)
    except TypeError:  # a model_dump() without these kwargs (fake/custom/v1)
        return dump()


def _dump_response(obj: Any) -> Any:
    """Serialize a NON-streaming Responses API object recording only the fields
    the API actually set (exclude_unset) -- NOT a full model_dump().

    A full dump materializes every declared field, including ones the API never
    sent (e.g. `namespace: null` on a function_call, `cache_write_tokens` on
    usage). That corrupts record/replay TWO ways: (1) revival then re-validates
    an explicit `null` the SDK types as a required int and fails; (2) the
    materialized field is marked "set" on the revived object, so when a
    multi-turn agent feeds that object back as the next request, it serializes
    the phantom field and the request diverges from the recorded one under strict
    matching. Recording exclude_unset (as the streaming path already does via
    `_dump_chunk`) captures exactly the wire payload, so `construct_type` revival
    round-trips faithfully. Falls back to a plain dump for non-pydantic objects."""
    dump = getattr(obj, "model_dump", None)
    if not callable(dump):
        return obj
    try:
        return dump(mode="json", exclude_unset=True)
    except TypeError:  # a model_dump() without these kwargs (fake/custom/v1)
        return dump()


def _clean_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop SDK 'not provided' sentinels (NotGiven/Omit) from the recorded
    request. They carry no information, aren't JSON-able, and their reprs
    would only add noise to fingerprints and diffs."""
    return {
        k: v for k, v in kwargs.items() if type(v).__name__ not in ("NotGiven", "Omit")
    }


_RAW_RESPONSE_VALUES = frozenset({"true", "raw"})
# openai's `to_raw_response_wrapper` stamps "true"; Groq/Together/Fireworks's
# (a newer Stainless codegen template, confirmed by reading all four SDKs'
# `to_raw_response_wrapper` source) stamps "raw" instead -- same header name,
# same wire-level meaning ("give me the raw response, I'll .parse() it
# myself"), different literal value. Accept both so one surface definition
# covers every Stainless-generated SDK without a per-provider override.


def _is_raw_request(kwargs: dict[str, Any]) -> bool:
    """Detect `client.with_raw_response.create(...)` invocations.

    Frameworks like LangChain call the SDK through the raw-response
    wrapper (marked by this header) and then `.parse()` the result
    themselves. The raw HTTP response object is not JSON-able, so we
    record the *parsed* completion and serve a shim back.
    """
    return (kwargs.get("extra_headers") or {}).get(
        "X-Stainless-Raw-Response"
    ) in _RAW_RESPONSE_VALUES


def _is_streaming_raw_request(kwargs: dict[str, Any]) -> bool:
    """Detect `client.with_streaming_response.create(...)` (header value
    'stream', not 'true'). That path returns a raw SSE `APIResponse` context
    manager -- not JSON-able and not a chunk stream -- so we cannot record it
    faithfully; the caller is warned and passed straight through to live."""
    return (kwargs.get("extra_headers") or {}).get(
        "X-Stainless-Raw-Response"
    ) == "stream"


def _warn_streaming_raw_unsupported(event_name: str) -> None:
    # A positive provider depth means an OUTER rewind layer owns this call --
    # e.g. the Responses `with_streaming_response` shim driving the underlying
    # `responses.create` at record time. That inner call carries the raw-stream
    # header and would otherwise fire this warning even though the outer shim
    # is faithfully recording the stream. Same signal `intercept()` and
    # `stream_intercept()` use for nested provider calls: one mechanism, not a
    # bespoke flag.
    if _provider_depth.get() > 0:
        return
    warnings.warn(
        f"rewind: {event_name} was called via `with_streaming_response` (raw SSE); "
        f"this path can't be recorded faithfully and is passed through to the live "
        f"API untouched. Use `.stream(...)`, `create(stream=True)`, or "
        f"`with_raw_response` for offline replay.",
        LossySerializationWarning,
        stacklevel=3,
    )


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
        self.headers: dict[str, str] = {"x-rewind-replayed": "true"}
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


class ReviveFallbackWarning(UserWarning):
    """Replay could not revive a recorded payload into its SDK type and served
    the raw dict instead.

    The trace is intact -- what changed is the type layer on top of it: the
    provider SDK isn't installed at replay time, or the SDK internals revival
    relies on moved. Framework code reading typed attributes off the response
    (`resp.choices[0].message`) will fail against the dict; this warning names
    rewind as the cause so that failure isn't a mystery."""


# One warning per distinct label per process: chunk revivers run per-chunk and
# a broken revival would otherwise warn thousands of times per stream.
_REVIVE_FALLBACK_WARNED: set[str] = set()


def _revive_fallback(label: str, data: Any) -> Any:
    """Return `data` unchanged, warning ONCE per `label` that revival degraded
    to the raw dict."""
    if label not in _REVIVE_FALLBACK_WARNED:
        _REVIVE_FALLBACK_WARNED.add(label)
        warnings.warn(
            f"rewind: could not revive a recorded {label} payload into its SDK "
            f"type; serving the raw dict instead (SDK missing at replay time, "
            f"or its internals changed). Code reading typed attributes off "
            f"this response will fail -- install/pin the SDK this trace was "
            f"recorded against for full-fidelity replay.",
            ReviveFallbackWarning,
            stacklevel=4,
        )
    return data


def _type_label(provider: str, type_: Any) -> str:
    return f"{provider} {getattr(type_, '__name__', None) or str(type_)}"


def _check_type_canary(provider: str, module: str, type_name: str) -> None:
    """Type-import canary for plain-pydantic SDKs.

    Stainless/Fern SDKs get `_check_revival_canary` (their lenient
    `construct_type` is the dependency); SDKs whose revival is a plain
    `Model.model_validate` depend only on the TYPE being importable -- warn at
    patch time when it is gone, instead of a first-replay surprise."""
    import importlib

    try:
        mod = importlib.import_module(module)
        ok = isinstance(getattr(mod, type_name, None), type)
    except Exception:
        ok = False
    if not ok:
        _warn_patch_gap(
            f"{provider}:type:{module}.{type_name}",
            f"{module}.{type_name} is unavailable in the installed {provider} "
            f"SDK; recording works, but replayed responses will degrade to "
            f"plain dicts (a ReviveFallbackWarning will fire). The SDK layout "
            f"moved -- check for a newer rewind release.",
        )


def _construct_openai(type_: Any, data: Any) -> Any:
    """Build an openai SDK model from recorded JSON the SAME lenient way the SDK
    builds it from an HTTP body -- via `openai._models.construct_type`, which
    tolerates fields the API omitted or nulled.

    Strict `model_validate` is NOT symmetric with how the SDK parses its own
    responses, and the gap is a cross-version trap: openai>=2.45 types
    `usage.input_tokens_details.cache_write_tokens` as a *required* int, but the
    API can omit it, so the SDK's lenient parser leaves the live object holding
    `None`; rewind records that `None` (or drops the field), and on replay a
    strict `model_validate` then rejects it -- revival raises, we degrade to the
    raw dict, and the framework crashes on `response.usage`. `construct_type`
    mirrors the SDK exactly. Degrades to `model_validate`, then the raw data --
    same philosophy as the callers."""
    if not isinstance(data, dict):
        return data
    try:
        from openai._models import construct_type  # type: ignore[import-not-found]

        return construct_type(type_=type_, value=data)
    except Exception:
        try:
            return type_.model_validate(data)
        except Exception:
            return _revive_fallback(_type_label("openai", type_), data)


def _construct_stainless(module_name: str, type_: Any, data: Any) -> Any:
    """`_construct_openai`, generalized to any Stainless-generated SDK.

    Groq, Together AI, and Fireworks are each Stainless clones of the exact
    same architecture openai's own SDK uses (confirmed by inspection: each
    ships `<module>._models.construct_type(type_=, value=)` with the identical
    signature) -- so ONE helper drives all of them rather than three
    near-duplicates of `_construct_openai`. Each provider's OWN
    `<module>._models` is used (not openai's), since the lenient tolerance
    they provide is specific to that SDK's own generated types."""
    if not isinstance(data, dict):
        return data
    try:
        import importlib

        construct_type = importlib.import_module(f"{module_name}._models").construct_type
        return construct_type(type_=type_, value=data)
    except Exception:
        try:
            return type_.model_validate(data)
        except Exception:
            return _revive_fallback(_type_label(module_name, type_), data)


def _revive_openai(openai_mod: Any, data: dict[str, Any]) -> Any:
    """Recorded JSON -> openai.types.chat.ChatCompletion (best effort)."""
    try:
        from openai.types.chat import ChatCompletion  # type: ignore

        return _construct_openai(ChatCompletion, data)
    except Exception:
        # unknown SDK layout: hand back the JSON
        return _revive_fallback("openai ChatCompletion", data)


def _revive_openai_chunk(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    try:
        from openai.types.chat import ChatCompletionChunk

        return _construct_openai(ChatCompletionChunk, data)
    except Exception:
        return _revive_fallback("openai ChatCompletionChunk", data)


def _revive_openai_parsed(data: dict[str, Any], kwargs: dict[str, Any]) -> Any:
    """Recorded JSON -> openai ParsedChatCompletion (best effort).

    High fidelity: re-run the SDK's own `parse_chat_completion` with the live
    `response_format`/`tools` so `.choices[].message.parsed` comes back as the
    caller's typed pydantic model, not a bare dict. Falls back to
    `ParsedChatCompletion.model_validate` (dict `.parsed`), then to the raw
    dict -- mirroring `_revive_openai`'s degrade-gracefully philosophy."""
    try:
        from openai.lib._parsing import parse_chat_completion  # type: ignore[import-not-found]
        from openai.types.chat import ChatCompletion

        # `parse_chat_completion` is a private SDK helper whose exact signature
        # (and the accepted types for response_format/input_tools) shifts across
        # openai versions; call it through an Any ref so the strict gate does
        # not bind to one version's stub. Any mismatch degrades below.
        _parse: Any = parse_chat_completion
        return _parse(
            response_format=kwargs.get("response_format"),
            # A tool-less parse records no "tools"; newer openai treats
            # input_tools=None as "given" and then iterates it, raising
            # TypeError that the except below would swallow into a dict-`.parsed`
            # fallback. An empty list is the faithful "no tools" value.
            input_tools=kwargs.get("tools") or [],
            chat_completion=_construct_openai(ChatCompletion, data),
        )
    except Exception:
        try:
            from openai.types.chat import ParsedChatCompletion

            return _construct_openai(ParsedChatCompletion, data)
        except Exception:
            return _revive_fallback("openai ParsedChatCompletion", data)


def _revive_openai_response(data: Any) -> Any:
    """Recorded JSON -> openai.types.responses.Response (best effort).

    The Responses API's top-level object; falls back to the dict when openai
    (or the type) is unavailable, mirroring `_revive_openai`."""
    if not isinstance(data, dict):
        return data
    try:
        from openai.types.responses import Response  # type: ignore[import-not-found]

        return _construct_openai(Response, data)
    except Exception:
        return _revive_fallback("openai Response", data)


def _revive_openai_response_chunk(data: Any) -> Any:
    """Recorded JSON -> a concrete openai Responses stream event (best effort).

    The `ResponseStreamEvent` union is discriminated on `type`; the SDK's
    `construct_type` reconstructs the right concrete class (ResponseTextDeltaEvent,
    ResponseCompletedEvent, ...) the same lenient way it builds them off the wire
    -- see `_construct_openai` for why strict validation is the wrong tool here.
    Falls back to the dict when openai is unavailable, mirroring
    `_revive_openai_chunk`."""
    if not isinstance(data, dict):
        return data
    try:
        from openai.types.responses import ResponseStreamEvent  # type: ignore[import-not-found]

        return _construct_openai(ResponseStreamEvent, data)
    except Exception:
        return _revive_fallback("openai ResponseStreamEvent", data)


def _revive_openai_response_parsed(data: dict[str, Any], kwargs: dict[str, Any]) -> Any:
    """Recorded JSON -> openai ParsedResponse (best effort).

    High fidelity: re-run the SDK's own `parse_response` with the live
    `text_format`/`tools` so `.output_parsed` comes back as the caller's typed
    pydantic model, not a bare dict. Falls back to a plain `Response`, then to
    the raw dict -- mirroring `_revive_openai_parsed`."""
    try:
        from openai.lib._parsing._responses import parse_response  # type: ignore[import-not-found]
        from openai.types.responses import Response

        # `parse_response` is a private SDK helper whose signature shifts across
        # openai versions; call it through an Any ref so the strict gate does
        # not bind to one version's stub. Any mismatch degrades below.
        _parse: Any = parse_response
        return _parse(
            text_format=kwargs.get("text_format"),
            input_tools=kwargs.get("tools") or [],
            response=_construct_openai(Response, data),
        )
    except Exception:
        return _revive_openai_response(data)


def _revive_openai_embeddings(data: Any) -> Any:
    """Recorded JSON -> openai.types.CreateEmbeddingResponse (best effort)."""
    if not isinstance(data, dict):
        return data
    try:
        from openai.types import CreateEmbeddingResponse  # type: ignore[import-not-found]

        return _construct_openai(CreateEmbeddingResponse, data)
    except Exception:
        return _revive_fallback("openai CreateEmbeddingResponse", data)


def _revive_litellm_embedding(litellm_mod: Any, data: Any) -> Any:
    """Recorded JSON -> litellm.EmbeddingResponse (best effort)."""
    if not isinstance(data, dict):
        return data
    try:
        return litellm_mod.EmbeddingResponse.model_validate(data)
    except Exception:
        try:
            return litellm_mod.EmbeddingResponse(**data)
        except Exception:
            return _revive_fallback("litellm EmbeddingResponse", data)


def _revive_litellm(litellm_mod: Any, data: dict[str, Any]) -> Any:
    """Recorded JSON -> litellm.ModelResponse (best effort)."""
    try:
        return litellm_mod.ModelResponse.model_validate(data)
    except Exception:
        try:
            return litellm_mod.ModelResponse(**data)
        except Exception:
            return _revive_fallback("litellm ModelResponse", data)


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
    return _revive_fallback("litellm ModelResponseStream", data)


def _construct_anthropic(type_: Any, data: Any) -> Any:
    """Anthropic twin of `_construct_openai`: build a model the lenient way the
    (also Stainless-generated) anthropic SDK builds it from an HTTP body, via
    `anthropic._models.construct_type`. Strict `model_validate` is not symmetric
    with the SDK's own parsing, so it breaks the moment the SDK adds a field the
    API can omit. Degrades to `model_validate`, then the raw data."""
    if not isinstance(data, dict):
        return data
    try:
        from anthropic._models import construct_type  # type: ignore[import-not-found]

        return construct_type(type_=type_, value=data)
    except Exception:
        try:
            return type_.model_validate(data)
        except Exception:
            return _revive_fallback(_type_label("anthropic", type_), data)


def _revive_anthropic(anthropic_mod: Any, data: dict[str, Any]) -> Any:
    """Recorded JSON -> anthropic.types.Message (best effort)."""
    try:
        from anthropic.types import Message  # type: ignore[import-not-found]

        return _construct_anthropic(Message, data)
    except Exception:
        # unknown SDK layout: hand back the JSON
        return _revive_fallback("anthropic Message", data)


def _revive_anthropic_beta(data: Any) -> Any:
    """Recorded JSON -> anthropic.types.beta.BetaMessage (best effort).

    `client.beta.messages.create` (what pydantic-ai and other frameworks call by
    default) returns a `BetaMessage`, a superset of `Message`. Revive it as the
    genuine beta type via the SDK's lenient constructor; fall back to a plain
    `Message` (shape-compatible for the common fields), then the raw dict."""
    if not isinstance(data, dict):
        return data
    try:
        from anthropic.types.beta import BetaMessage  # type: ignore[import-not-found]

        return _construct_anthropic(BetaMessage, data)
    except Exception:
        return _revive_anthropic(None, data)


def _revive_anthropic_parsed(data: Any, beta: bool = False) -> Any:
    """Recorded JSON -> anthropic.types.ParsedMessage (best effort).

    `messages.parse(..., output_format=Model)` returns a `ParsedMessage`, whose
    content blocks carry the structured `parsed` payload. The SDK ships one
    `ParsedMessage` for both namespaces (there is no `BetaParsedMessage`), so
    both parse surfaces revive through here; a `beta` call degrades to
    `BetaMessage` rather than plain `Message` when the parsed type is missing."""
    if not isinstance(data, dict):
        return data
    try:
        from anthropic.types import ParsedMessage  # type: ignore[import-not-found]

        return _construct_anthropic(ParsedMessage, data)
    except Exception:
        return _revive_anthropic_beta(data) if beta else _revive_anthropic(None, data)


def _revive_anthropic_chunk(data: Any) -> Any:
    """Recorded JSON -> a concrete anthropic Raw*StreamEvent (best effort).

    The raw event union is discriminated on `type`; the SDK's lenient
    `construct_type` reconstructs the right concrete class. Falls back to the
    dict when anthropic (or the type) is unavailable."""
    if not isinstance(data, dict):
        return data
    try:
        from anthropic.types import RawMessageStreamEvent

        return _construct_anthropic(RawMessageStreamEvent, data)
    except Exception:
        return _revive_fallback("anthropic RawMessageStreamEvent", data)


def _revive_anthropic_beta_chunk(data: Any) -> Any:
    """Recorded JSON -> a concrete anthropic BetaRaw*StreamEvent (best effort).
    Falls back to the non-beta raw event, then the dict."""
    if not isinstance(data, dict):
        return data
    try:
        from anthropic.types.beta import BetaRawMessageStreamEvent  # type: ignore[import-not-found]

        return _construct_anthropic(BetaRawMessageStreamEvent, data)
    except Exception:
        return _revive_anthropic_chunk(data)


def _revive_mcp(type_name: str, data: Any) -> Any:
    """Recorded JSON -> an mcp.types model (best effort). Falls back to the raw
    dict when mcp.types (or the specific type) can't be imported/validated."""
    if not isinstance(data, dict):
        return data
    try:
        import importlib

        mcp_types = importlib.import_module("mcp.types")
        return getattr(mcp_types, type_name).model_validate(data)
    except Exception:
        return _revive_fallback(f"mcp {type_name}", data)


def _is_stream_result(result: Any) -> bool:
    return isinstance(result, dict) and _STREAM_KEY in result


# -- the provider-surface factory ---------------------------------------------
#
# Every patched SDK call surface (chat create/parse, Responses create/parse,
# anthropic create, anthropic-beta create, litellm completion/acompletion)
# runs the SAME wrapper ladder:
#
#   streaming-raw guard -> request build (_clean_kwargs) -> raw detection ->
#   stream branch (lazy record / ReplayStream) -> raw branch (box + shim) ->
#   plain branch (intercept + revive-if-dict)
#
# What differs per surface is captured in a _Surface descriptor; the two
# builders below turn (original callable, descriptor) into the patched sync or
# async method. Adding a provider surface is a descriptor plus an installer
# line -- never a copied wrapper body -- and a fix to the ladder lands
# everywhere at once.


@dataclasses.dataclass(frozen=True)
class _Surface:
    """Everything provider-specific about one patched SDK call surface."""

    # Recorded event name, e.g. "openai.chat.completions.create".
    event_name: str
    # Recorded dict + live call kwargs -> revived SDK object. kwargs matter for
    # the structured-output parsers (response_format/text_format/tools).
    revive: Callable[[Any, dict[str, Any]], Any]
    # Recorded chunk -> revived SDK stream event. Required when supports_stream.
    revive_chunk: "Callable[[Any], Any] | None" = None
    # Raw path (`with_raw_response`): serialize r.parse() for recording. `_dump`
    # (full python-mode dump) for chat/anthropic, `_dump_response`
    # (exclude_unset json-mode) for Responses/beta -- per-surface because each
    # must keep recording the exact shape existing traces already carry.
    dump_raw: "Callable[[Any], Any] | None" = None
    # Plain path: None = return the live SDK object and let the session record
    # to_jsonable(obj) (chat/anthropic/litellm); a callable = record its output
    # while handing the caller the genuine live object via the nbox pattern
    # (Responses/beta record exclude_unset -- see _dump_response's docstring).
    dump_response: "Callable[[Any], Any] | None" = None
    # False for surfaces that never take stream=True (the .parse() helpers).
    supports_stream: bool = True
    # True for INHERENTLY-streaming methods (mistral chat.stream, cohere
    # chat_stream, gemini generate_content_stream): the call itself is the
    # stream -- there is no stream=True kwarg to key on.
    stream_method: bool = False
    # False for module-level functions with no raw-response wrapper (litellm):
    # skips the streaming-raw guard and the raw branch entirely.
    has_raw: bool = True
    # True for methods (call_args[0] is self, excluded from the recorded
    # request); False for module-level functions (litellm).
    bound: bool = True


def _build_sync_wrapper(original: Any, s: _Surface) -> Any:
    """The patched sync method for `s` -- see the ladder description above."""

    @functools.wraps(original)
    def patched(*call_args: Any, **kwargs: Any) -> Any:
        args = call_args[1:] if s.bound else call_args

        def run_live() -> Any:
            return original(*call_args, **kwargs)

        if s.has_raw and _is_streaming_raw_request(kwargs):
            if current_session() is not None:
                _warn_streaming_raw_unsupported(s.event_name)
            return run_live()
        request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
        raw = s.has_raw and _is_raw_request(kwargs)
        if s.supports_stream and (s.stream_method or kwargs.get("stream")):
            handled = stream_intercept("llm", s.event_name, request)
            if handled is None:  # no session: fully transparent passthrough
                return run_live()
            tag, payload = handled
            if tag == "replay":
                assert s.revive_chunk is not None
                stream: Any = ReplayStream(
                    (s.revive_chunk(c) for c in _stream_chunks(payload, s.event_name)),
                    error=_stream_error(payload), step=_stream_step(payload),
                )
            else:  # record live, lazily: chunks recorded as consumed
                # Depth guard around the live stream-open: a nested patched
                # provider (litellm streaming through the openai SDK) must not
                # record the same logical stream twice. intercept() does this
                # for non-stream calls; stream opens bypass intercept(), so the
                # guard lives here.
                token = _provider_depth.set(1)
                try:
                    res = run_live()
                except Exception as e:
                    payload.finalize(error=e, at_open=True)
                    raise
                finally:
                    _provider_depth.reset(token)
                if raw:
                    res = res.parse()
                stream = RecordingStream(res, payload, _dump_chunk)
            return RawResponseShim(stream) if raw else stream
        if raw:
            # LangChain-style: caller wants the raw wrapper and parses it. The
            # raw response object isn't JSON-able, so record the parsed payload
            # and serve a shim on replay.
            box: list[Any] = []

            def live_raw() -> Any:
                r = run_live()
                box.append(r)
                dump = s.dump_raw if s.dump_raw is not None else _dump
                return dump(r.parse())

            result = intercept("llm", s.event_name, request, live_raw)
            if box:  # live/record: hand back the genuine raw response
                return box[0]
            if isinstance(result, dict):
                result = s.revive(result, kwargs)
            return RawResponseShim(result)
        if s.dump_response is None:
            # Replay serves recorded JSON; live calls return SDK objects.
            # Revive dicts back into the SDK type so calling code (frameworks
            # doing `resp.choices[0].message`) sees the same shape either way.
            result = intercept("llm", s.event_name, request, run_live)
            if isinstance(result, dict):
                result = s.revive(result, kwargs)
            return result
        nbox: list[Any] = []

        def live() -> Any:
            r = run_live()
            nbox.append(r)
            assert s.dump_response is not None
            return s.dump_response(r)

        result = intercept("llm", s.event_name, request, live)
        if nbox:  # record: hand back the genuine SDK object
            return nbox[0]
        if isinstance(result, dict):
            result = s.revive(result, kwargs)
        return result

    return patched


def _build_async_wrapper(original: Any, s: _Surface) -> Any:
    """Async twin of `_build_sync_wrapper` -- same ladder, awaited live calls."""

    @functools.wraps(original)
    async def patched(*call_args: Any, **kwargs: Any) -> Any:
        args = call_args[1:] if s.bound else call_args

        async def run_live() -> Any:
            return await original(*call_args, **kwargs)

        if s.has_raw and _is_streaming_raw_request(kwargs):
            if current_session() is not None:
                _warn_streaming_raw_unsupported(s.event_name)
            return await run_live()
        request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
        raw = s.has_raw and _is_raw_request(kwargs)
        if s.supports_stream and (s.stream_method or kwargs.get("stream")):
            handled = stream_intercept("llm", s.event_name, request)
            if handled is None:
                return await run_live()
            tag, payload = handled
            if tag == "replay":
                assert s.revive_chunk is not None
                stream: Any = AsyncReplayStream(
                    (s.revive_chunk(c) for c in _stream_chunks(payload, s.event_name)),
                    error=_stream_error(payload), step=_stream_step(payload),
                )
            else:
                # See the sync builder: depth guard so a nested patched
                # provider's stream isn't recorded twice. Some SDKs' streaming
                # methods are plain functions returning an async iterable
                # rather than coroutines -- await only what is awaitable.
                token = _provider_depth.set(1)
                try:
                    maybe = original(*call_args, **kwargs)
                    res = await maybe if inspect.isawaitable(maybe) else maybe
                except Exception as e:
                    payload.finalize(error=e, at_open=True)
                    raise
                finally:
                    _provider_depth.reset(token)
                if raw:
                    res = res.parse()
                stream = AsyncRecordingStream(res, payload, _dump_chunk)
            return RawResponseShim(stream) if raw else stream
        if raw:
            box: list[Any] = []

            async def live_raw() -> Any:
                r = await run_live()
                box.append(r)
                dump = s.dump_raw if s.dump_raw is not None else _dump
                return dump(r.parse())

            result = await intercept_async("llm", s.event_name, request, live_raw)
            if box:
                return box[0]
            if isinstance(result, dict):
                result = s.revive(result, kwargs)
            return RawResponseShim(result)
        if s.dump_response is None:
            result = await intercept_async("llm", s.event_name, request, run_live)
            if isinstance(result, dict):
                result = s.revive(result, kwargs)
            return result
        nbox: list[Any] = []

        async def live() -> Any:
            r = await run_live()
            nbox.append(r)
            assert s.dump_response is not None
            return s.dump_response(r)

        result = await intercept_async("llm", s.event_name, request, live)
        if nbox:
            return nbox[0]
        if isinstance(result, dict):
            result = s.revive(result, kwargs)
        return result

    return patched


def _build_async_gen_wrapper(original: Any, s: _Surface) -> Any:
    """Wrapper for stream_method surfaces whose ASYNC original is an
    async-generator function (cohere's AsyncClientV2.chat_stream): callers
    write `async for e in client.chat_stream(...)` with NO await, so the
    patched method must stay a plain callable returning an async iterable --
    an `async def` wrapper would break that calling convention. Interception
    runs lazily on first iteration, exactly like the real async generator
    defers its body."""

    @functools.wraps(original)
    def patched(*call_args: Any, **kwargs: Any) -> Any:
        args = call_args[1:] if s.bound else call_args
        request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}

        async def gen() -> Any:
            handled = stream_intercept("llm", s.event_name, request)
            if handled is None:  # no session (or nested provider): passthrough
                async for c in original(*call_args, **kwargs):
                    yield c
                return
            tag, payload = handled
            if tag == "replay":
                assert s.revive_chunk is not None
                replay_stream = AsyncReplayStream(
                    (s.revive_chunk(c) for c in _stream_chunks(payload, s.event_name)),
                    error=_stream_error(payload), step=_stream_step(payload),
                )
                async for c in replay_stream:
                    yield c
                return
            token = _provider_depth.set(1)
            try:
                res = original(*call_args, **kwargs)
                if inspect.isawaitable(res):
                    res = await res
            except Exception as e:
                payload.finalize(error=e, at_open=True)
                raise
            finally:
                _provider_depth.reset(token)
            rec = AsyncRecordingStream(res, payload, _dump_chunk)
            try:
                async for c in rec:
                    yield c
            finally:
                await rec.close()  # idempotent; aborts + finalizes early exits

        return gen()

    return patched


def _install_surface(
    undos: "list[Callable[[], None]]", target: Any, attr: str,
    surface: _Surface, *, is_async: bool, gap: "str | None" = None,
) -> None:
    """Guarded install: a no-op when the target class or method is absent.

    `gap` names the surface for a PatchGapWarning when it is missing: pass it
    whenever absence means "the SDK layout moved" (the enclosing module/
    namespace imported fine but the expected class or method is gone). Leave
    it None only where absence is an EXPECTED old-SDK condition."""
    if target is None or getattr(target, attr, None) is None:
        if gap is not None:
            mode = "async" if is_async else "sync"
            _warn_patch_gap(
                f"{surface.event_name}:{attr}:{mode}",
                f"could not intercept {gap} ({mode}): the installed SDK does "
                f"not expose it where this rewind release expects, so calls "
                f"through it will be neither recorded nor replayed. The SDK "
                f"layout moved -- check for a newer rewind release.",
            )
        return
    build: Callable[[Any, _Surface], Any]
    if (
        is_async
        and surface.stream_method
        and inspect.isasyncgenfunction(inspect.unwrap(getattr(target, attr)))
    ):
        # async-generator original: preserve the no-await calling convention.
        build = _build_async_gen_wrapper
    else:
        build = _build_async_wrapper if is_async else _build_sync_wrapper
    undos.append(_install_patch(target, attr, lambda orig: build(orig, surface)))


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
    chat_create = _Surface(
        event_name="openai.chat.completions.create",
        revive=lambda d, kw: _revive_openai(openai, d),
        revive_chunk=_revive_openai_chunk,
        dump_raw=_dump,
    )
    _install_surface(
        undos, completions_mod.Completions, "create", chat_create, is_async=False,
        gap="openai chat.completions.create",
    )
    _install_surface(
        undos, getattr(completions_mod, "AsyncCompletions", None), "create",
        chat_create, is_async=True, gap="openai chat.completions.create",
    )

    _patch_openai_parse(openai, completions_mod, undos)
    _patch_openai_responses(openai, undos)
    _patch_openai_embeddings(openai, undos)
    _check_revival_canary("openai", "openai._models")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


def patch_thread_pool() -> Callable[[], None]:
    """Propagate the submitting thread's contextvars context into stdlib
    ``concurrent.futures.ThreadPoolExecutor`` workers, so rewind records/replays
    decorated and patched-provider calls made via ``executor.submit(...)`` /
    ``executor.map(...)``.

    Stdlib thread pools start each worker with an EMPTY context, so without this
    a call in a worker finds no session and is neither recorded nor replayed (a
    one-time ``ThreadlessCallWarning`` fires). This is only for RAW thread pools:
    asyncio tasks inherit the context already, and well-behaved frameworks copy
    it themselves (e.g. LangChain fans out over its own context-copying
    ``ContextThreadPoolExecutor``, which subclasses/overrides ``submit`` and is
    unaffected by this patch) -- those already record fine without it.

    Because worker completion order is nondeterministic, replay such runs with
    ``match="parallel"`` (identity-based) rather than the default strict
    positional matcher. Returns an ``unpatch()``; refcounted, so overlapping
    ``patch_thread_pool()`` calls compose safely.
    """
    import concurrent.futures as _cf

    def _build(original_submit: Any) -> Any:
        @functools.wraps(original_submit)
        def submit(self: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            # Snapshot the caller's context (which carries the active session)
            # and run the task inside a copy of it on the worker thread.
            ctx = contextvars.copy_context()
            return original_submit(self, lambda: ctx.run(fn, *args, **kwargs))

        return submit

    return _install_patch(_cf.ThreadPoolExecutor, "submit", _build)


def _patch_openai_responses(openai: Any, undos: list[Callable[[], None]]) -> None:
    """Patch the OpenAI **Responses API** (`client.responses.create`,
    openai>=1.66). It reaches the network by a different path than
    `chat.completions.create` and is what the OpenAI Agents SDK uses by
    default, so without this an agent on the Responses API goes live during
    record and crashes offline on replay. Recorded under
    `openai.responses.create`; replay revives the typed `Response`. A no-op on
    SDKs that predate the API (guarded by module/attr existence)."""
    try:
        # The `responses` submodule is not auto-imported by `import openai`, so
        # it is absent as an attribute of `openai.resources`; import it directly.
        import importlib

        responses_mod = importlib.import_module("openai.resources.responses")
    except Exception:
        return
    responses_create = _Surface(
        event_name="openai.responses.create",
        revive=lambda d, kw: _revive_openai_response(d),
        revive_chunk=_revive_openai_response_chunk,
        dump_raw=_dump_response,
        dump_response=_dump_response,
    )
    # From here on the `responses` module imported fine, so a missing class or
    # method is a moved layout, not an old SDK: every install names its gap.
    _install_surface(
        undos, getattr(responses_mod, "Responses", None), "create",
        responses_create, is_async=False, gap="openai responses.create",
    )
    _install_surface(
        undos, getattr(responses_mod, "AsyncResponses", None), "create",
        responses_create, is_async=True, gap="openai responses.create",
    )

    _patch_openai_responses_parse(responses_mod, undos)
    _patch_openai_responses_streaming(responses_mod, undos)


def _patch_openai_responses_parse(
    responses_mod: Any, undos: list[Callable[[], None]]
) -> None:
    """Patch the Responses structured-output helper `Responses.parse` /
    `AsyncResponses.parse` (openai>=1.66). Like `chat.completions.parse` it
    reaches the network by its own path, so it needs its own patch. Recorded
    under `openai.responses.parse`; replay rehydrates the typed `.output_parsed`
    via the SDK's `parse_response`. Raw-wrapper and streaming-raw variants are
    handled exactly as the create patch does. A no-op on SDKs without the
    helper (guarded by attr existence)."""
    responses_parse = _Surface(
        event_name="openai.responses.parse",
        revive=_revive_openai_response_parsed,
        dump_raw=_dump_response,
        dump_response=_dump_response,
        supports_stream=False,
    )
    _install_surface(
        undos, getattr(responses_mod, "Responses", None), "parse",
        responses_parse, is_async=False, gap="openai responses.parse",
    )
    _install_surface(
        undos, getattr(responses_mod, "AsyncResponses", None), "parse",
        responses_parse, is_async=True, gap="openai responses.parse",
    )


# -- Responses `with_streaming_response.create` (raw-SSE streaming) -----------
#
# The OpenAI Agents SDK's `Runner.run_streamed` streams via
#   cm = client.responses.with_streaming_response.create(..., stream=True)
#   api_response = await cm.__aenter__()          # (sync `with` for the sync SDK)
#   stream = await api_response.parse()           # a Stream[ResponseStreamEvent]
#   async for event in stream: ...
#   await cm.__aexit__(...)
# i.e. the raw-SSE path (`X-Stainless-Raw-Response: stream`). rewind's plain
# `create(stream=True)` patch deliberately passes this through, so before this
# an Agents-SDK streamed run recorded ZERO events. These shims sit at the
# `with_streaming_response.create` boundary and reuse the ordinary streaming
# record/replay machinery (StreamRecorder + AsyncRecordingStream/ReplayStream)
# by mimicking the api-response surface the SDK actually touches: an awaitable
# `.parse()` and a `.request_id` attribute.


class _RecordStreamingAPIResponse:
    """Record-mode stand-in for the streamed APIResponse (sync)."""

    def __init__(self, inner: Any, recorder: StreamRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def parse(self) -> Any:
        try:
            stream = self._inner.parse()
        except BaseException as e:
            self._recorder.finalize(error=e, at_open=True)
            raise
        return RecordingStream(stream, self._recorder, _dump_chunk)

    def __getattr__(self, name: str) -> Any:  # request_id, headers, http_response...
        return getattr(self._inner, name)


class _AsyncRecordStreamingAPIResponse:
    """Record-mode stand-in for the streamed APIResponse (async)."""

    def __init__(self, inner: Any, recorder: StreamRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    async def parse(self) -> Any:
        try:
            stream = await self._inner.parse()
        except BaseException as e:
            self._recorder.finalize(error=e, at_open=True)
            raise
        return AsyncRecordingStream(stream, self._recorder, _dump_chunk)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ReplayStreamingAPIResponse:
    """Replay-mode stand-in: serves recorded chunks, never touches the network."""

    def __init__(self, payload: Any, event_name: str, *, is_async: bool) -> None:
        self._payload = payload
        self._event_name = event_name
        self._is_async = is_async

    request_id = None  # SDK reads this via getattr(..., None)

    def _stream(self) -> Any:
        chunks = (
            _revive_openai_response_chunk(c)
            for c in _stream_chunks(self._payload, self._event_name)
        )
        err = _stream_error(self._payload)
        step = _stream_step(self._payload)
        if self._is_async:
            return AsyncReplayStream(chunks, err, step=step)
        return ReplayStream(chunks, err, step=step)

    def parse(self) -> Any:
        # Awaited by the async SDK, called plainly by the sync SDK. Returning the
        # already-built stream works for the sync path; the async path needs an
        # awaitable, so hand back a coroutine there.
        if self._is_async:
            async def _aparse() -> Any:
                return self._stream()

            return _aparse()
        return self._stream()


class _RecordStreamingCM:
    """Sync record context manager wrapping the SDK's ResponseContextManager."""

    def __init__(self, open_cm: Callable[[], Any], recorder: StreamRecorder) -> None:
        self._open_cm = open_cm
        self._recorder = recorder
        self._cm: Any = None

    def __enter__(self) -> Any:
        self._cm = self._open_cm()
        # Depth guard: the inner (patched) responses.create call this __enter__
        # triggers belongs to THIS shim -- suppress its raw-stream warning and
        # any nested interception, exactly like a nested provider call.
        token = _provider_depth.set(1)
        try:
            inner = self._cm.__enter__()
        except BaseException as e:
            self._recorder.finalize(error=e, at_open=True)
            raise
        finally:
            _provider_depth.reset(token)
        return _RecordStreamingAPIResponse(inner, self._recorder)

    def __exit__(self, *exc: Any) -> Any:
        self._recorder.finalize(truncated=True)  # no-op if already finalized
        if self._cm is not None:
            return self._cm.__exit__(*exc)
        return None


class _AsyncRecordStreamingCM:
    """Async record context manager wrapping the SDK's AsyncResponseContextManager."""

    def __init__(self, open_cm: Callable[[], Any], recorder: StreamRecorder) -> None:
        self._open_cm = open_cm
        self._recorder = recorder
        self._cm: Any = None

    async def __aenter__(self) -> Any:
        self._cm = self._open_cm()
        # See _RecordStreamingCM.__enter__: the inner patched call is ours.
        token = _provider_depth.set(1)
        try:
            inner = await self._cm.__aenter__()
        except BaseException as e:
            self._recorder.finalize(error=e, at_open=True)
            raise
        finally:
            _provider_depth.reset(token)
        return _AsyncRecordStreamingAPIResponse(inner, self._recorder)

    async def __aexit__(self, *exc: Any) -> Any:
        self._recorder.finalize(truncated=True)
        if self._cm is not None:
            return await self._cm.__aexit__(*exc)
        return None


class _ReplayStreamingCM:
    """Sync/async replay context manager -- opens nothing, serves the trace."""

    def __init__(self, payload: Any, event_name: str, *, is_async: bool) -> None:
        self._resp = _ReplayStreamingAPIResponse(payload, event_name, is_async=is_async)

    def __enter__(self) -> Any:
        return self._resp

    def __exit__(self, *exc: Any) -> None:
        return None

    async def __aenter__(self) -> Any:
        return self._resp

    async def __aexit__(self, *exc: Any) -> None:
        return None


def _patch_openai_responses_streaming(
    responses_mod: Any, undos: list[Callable[[], None]]
) -> None:
    """Patch `ResponsesWithStreamingResponse` / `AsyncResponsesWithStreamingResponse`
    so `with_streaming_response.create(stream=True)` records & replays offline.

    The wrapper classes set `self.create` as an instance attribute in `__init__`
    (via `(async_)to_streamed_response_wrapper`), so we wrap `__init__` and
    replace `self.create` with a rewind-aware version afterwards. Non-streaming
    or session-less calls pass straight through to the original. A no-op on SDKs
    that lack these classes."""
    event_name = "openai.responses.create"
    for cls_name, is_async in (
        ("ResponsesWithStreamingResponse", False),
        ("AsyncResponsesWithStreamingResponse", True),
    ):
        target = getattr(responses_mod, cls_name, None)
        if target is None or not hasattr(target, "__init__"):
            # The responses module imported but the streaming-wrapper class is
            # gone: the OpenAI Agents SDK's Runner.run_streamed path would
            # silently degrade to per-call pass-through warnings. Say so now.
            _warn_patch_gap(
                f"openai:{cls_name}",
                f"could not hook openai.resources.responses.{cls_name}: the "
                f"installed SDK does not expose it, so raw-SSE streaming "
                f"(the OpenAI Agents SDK's Runner.run_streamed) will pass "
                f"through unrecorded (each call warns). The SDK layout moved "
                f"-- check for a newer rewind release.",
            )
            continue

        def _build_init(original_init: Any, is_async: bool = is_async) -> Any:
            @functools.wraps(original_init)
            def patched_init(self: Any, *a: Any, **k: Any) -> None:
                original_init(self, *a, **k)
                original_create = getattr(self, "create", None)
                if callable(original_create):
                    self.create = _make_streaming_create(
                        original_create, event_name, is_async
                    )

            return patched_init

        undos.append(_install_patch(target, "__init__", _build_init))


def _make_streaming_create(original_create: Any, event_name: str, is_async: bool) -> Any:
    """Build the rewind-aware replacement for a `with_streaming_response.create`
    instance attribute. `original_create(*a, **k)` returns the SDK's
    (Async)ResponseContextManager synchronously; the network is deferred to
    `__enter__`/`__aenter__`."""

    def create(*args: Any, **kwargs: Any) -> Any:
        # Only intercept genuine streaming calls inside a session; everything
        # else (no session, or a non-stream raw call) passes straight through.
        if current_session() is None or not kwargs.get("stream"):
            return original_create(*args, **kwargs)
        request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
        handled = stream_intercept("llm", event_name, request)
        if handled is None:
            return original_create(*args, **kwargs)
        tag, payload = handled
        if tag == "replay":
            return _ReplayStreamingCM(payload, event_name, is_async=is_async)
        open_cm = functools.partial(original_create, *args, **kwargs)
        return (
            _AsyncRecordStreamingCM(open_cm, payload)
            if is_async
            else _RecordStreamingCM(open_cm, payload)
        )

    return create


def _patch_openai_parse(
    openai: Any, completions_mod: Any, undos: list[Callable[[], None]]
) -> None:
    """Patch the structured-output helper `Completions.parse` /
    `AsyncCompletions.parse` (openai>=1.40). It reaches the network by a
    different path than `create`, so it needs its own patch. Recorded under
    `openai.chat.completions.parse`; replay rehydrates the typed `.parsed`.
    A no-op on SDKs that predate the helper (guarded by attr existence)."""
    chat_parse = _Surface(
        event_name="openai.chat.completions.parse",
        revive=_revive_openai_parsed,
        dump_raw=_dump,
        supports_stream=False,
    )
    _install_surface(
        undos, completions_mod.Completions, "parse", chat_parse, is_async=False,
        gap="openai chat.completions.parse (structured output; openai>=1.40)",
    )
    _install_surface(
        undos, getattr(completions_mod, "AsyncCompletions", None), "parse",
        chat_parse, is_async=True,
        gap="openai chat.completions.parse (structured output; openai>=1.40)",
    )


def _patch_openai_embeddings(openai: Any, undos: "list[Callable[[], None]]") -> None:
    """Patch `client.embeddings.create` (sync + async, incl. with_raw_response).

    Embeddings are the retrieval half of most agents; previously they were
    unrecorded, so a replayed RAG agent silently embedded LIVE. Never streams.
    Class-level, so Azure OpenAI and every OpenAI-compatible embeddings
    endpoint driven through the openai SDK are covered for free. Recorded
    under kind="llm" so token accounting counts the (input-only) usage."""
    try:
        import importlib

        emb_mod = importlib.import_module("openai.resources.embeddings")
    except Exception:
        # Embeddings have shipped since openai 1.0: absence means the layout
        # moved, not an old SDK -- say so at patch time.
        _warn_patch_gap(
            "openai:embeddings-module",
            "could not import openai.resources.embeddings: embeddings calls "
            "will be neither recorded nor replayed. The SDK layout moved -- "
            "check for a newer rewind release.",
        )
        return
    embeddings_create = _Surface(
        event_name="openai.embeddings.create",
        revive=lambda d, kw: _revive_openai_embeddings(d),
        supports_stream=False,
        dump_raw=_dump,
    )
    _install_surface(
        undos, getattr(emb_mod, "Embeddings", None), "create",
        embeddings_create, is_async=False, gap="openai embeddings.create",
    )
    _install_surface(
        undos, getattr(emb_mod, "AsyncEmbeddings", None), "create",
        embeddings_create, is_async=True, gap="openai embeddings.create",
    )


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
    litellm_surface = _Surface(
        event_name="litellm.completion",
        revive=lambda d, kw: _revive_litellm(litellm, d),
        revive_chunk=lambda c: _revive_litellm_chunk(litellm, c),
        has_raw=False,  # module-level functions: no with_raw_response wrapper
        bound=False,
    )
    _install_surface(
        undos, litellm, "completion", litellm_surface, is_async=False,
        gap="litellm.completion",
    )
    _install_surface(
        undos, litellm, "acompletion",
        dataclasses.replace(litellm_surface, event_name="litellm.acompletion"),
        is_async=True, gap="litellm.acompletion",
    )
    embedding_surface = _Surface(
        event_name="litellm.embedding",
        revive=lambda d, kw: _revive_litellm_embedding(litellm, d),
        supports_stream=False,  # embeddings never stream
        has_raw=False,
        bound=False,
    )
    _install_surface(
        undos, litellm, "embedding", embedding_surface, is_async=False,
        gap="litellm.embedding",
    )
    _install_surface(
        undos, litellm, "aembedding",
        dataclasses.replace(embedding_surface, event_name="litellm.aembedding"),
        is_async=True, gap="litellm.aembedding",
    )
    _check_type_canary("litellm", "litellm", "EmbeddingResponse")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- gemini (google-genai, the unified SDK; NOT legacy google-generativeai) -----


def _construct_genai(type_name: str, data: Any) -> Any:
    """Recorded JSON -> a google-genai pydantic model (best effort). Plain
    pydantic v2 with extra='forbid': `model_validate` round-trips our own
    dumps exactly; genuine version drift degrades to the dict with the usual
    loud warning."""
    if not isinstance(data, dict):
        return data
    try:
        from google.genai import types as genai_types  # type: ignore[import-not-found]

        return getattr(genai_types, type_name).model_validate(data)
    except Exception:
        return _revive_fallback(f"gemini {type_name}", data)


def patch_gemini() -> Callable[[], None]:
    """Intercept the google-genai SDK (`from google import genai` -- the
    unified SDK that also serves Vertex; the legacy `google-generativeai`
    package is NOT covered). Returns an unpatch().

    Patches `Models`/`AsyncModels` `generate_content`,
    `generate_content_stream` (an inherently-streaming method), and
    `embed_content`. Replay revives the typed pydantic models.
    """
    try:
        import google.genai.models as genai_models  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            "patch_gemini() requires the `google-genai` package"
        ) from e

    undos: list[Callable[[], None]] = []
    sync_cls = getattr(genai_models, "Models", None)
    async_cls = getattr(genai_models, "AsyncModels", None)

    generate_surface = _Surface(
        event_name="gemini.models.generate_content",
        revive=lambda d, kw: _construct_genai("GenerateContentResponse", d),
        supports_stream=False,  # streaming is generate_content_stream()
        has_raw=False,
    )
    stream_surface = _Surface(
        event_name="gemini.models.generate_content_stream",
        revive=lambda d, kw: d,  # stream-only surface: the plain path never runs
        revive_chunk=lambda c: _construct_genai("GenerateContentResponse", c),
        stream_method=True,
        has_raw=False,
    )
    embed_surface = _Surface(
        event_name="gemini.models.embed_content",
        revive=lambda d, kw: _construct_genai("EmbedContentResponse", d),
        supports_stream=False,
        has_raw=False,
    )
    for target, is_async in ((sync_cls, False), (async_cls, True)):
        mode = "async " if is_async else ""
        _install_surface(
            undos, target, "generate_content", generate_surface,
            is_async=is_async, gap=f"gemini {mode}models.generate_content",
        )
        _install_surface(
            undos, target, "generate_content_stream", stream_surface,
            is_async=is_async, gap=f"gemini {mode}models.generate_content_stream",
        )
        _install_surface(
            undos, target, "embed_content", embed_surface,
            is_async=is_async, gap=f"gemini {mode}models.embed_content",
        )

    _check_type_canary("gemini", "google.genai.types", "GenerateContentResponse")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- cohere ---------------------------------------------------------------------


def _construct_cohere(type_name: str, data: Any) -> Any:
    """Recorded JSON -> a cohere (Fern-generated) model, the SAME lenient way
    the SDK parses wire responses: `cohere.core.unchecked_base_model.
    construct_type` tolerates omitted/extra fields across SDK versions.
    Degrades to model_validate, then the raw dict with a loud warning --
    mirroring `_construct_openai`."""
    if not isinstance(data, dict):
        return data
    try:
        import cohere  # type: ignore[import-not-found]

        type_ = getattr(cohere, type_name)
    except Exception:
        return _revive_fallback(f"cohere {type_name}", data)
    try:
        from cohere.core.unchecked_base_model import (  # type: ignore[import-not-found]
            construct_type,
        )

        return construct_type(type_=type_, object_=data)
    except Exception:
        try:
            return type_.model_validate(data)
        except Exception:
            return _revive_fallback(f"cohere {type_name}", data)


def _construct_cohere_v1_embed(data: Any) -> Any:
    """Recorded JSON -> the legacy v1 embed response, which -- unlike V2's
    (where `embedding_types` is a REQUIRED param, so the shape is fixed) --
    varies by whether the caller passed `embedding_types`: omitting it (the
    common case) returns `EmbeddingsFloatsEmbedResponse`, passing it returns
    `EmbeddingsByTypeEmbedResponse`. Both carry a `response_type` literal
    discriminator that round-trips through model_dump, so construct_type's
    own Union handling picks the right one from the recorded data alone --
    no request-shape inspection needed."""
    if not isinstance(data, dict):
        return data
    try:
        from typing import Union

        import cohere.types as cohere_types  # type: ignore[import-not-found]
        from cohere.core.unchecked_base_model import (  # type: ignore[import-not-found]
            construct_type,
        )

        # `construct_type`'s stub types `type_` as `type[Any]`; a runtime
        # Union special form is not one, but the real implementation accepts
        # (and discriminates) it -- verified against the installed SDK. Route
        # through Any so the static type doesn't fight the proven runtime
        # behavior, mirroring `type_: Any` on every other _construct_* here.
        union: Any = Union[
            cohere_types.EmbeddingsFloatsEmbedResponse,
            cohere_types.EmbeddingsByTypeEmbedResponse,
        ]
        result = construct_type(type_=union, object_=data)
        if result is None:  # discriminator didn't match either arm
            raise ValueError("cohere v1 embed union did not discriminate")
        return result
    except Exception:
        return _revive_fallback("cohere v1 embed response", data)


def patch_cohere() -> Callable[[], None]:
    """Intercept the Cohere SDK (cohere>=5): both the v2 API and the legacy
    v1 API. Returns an unpatch().

    Patches `ClientV2`/`AsyncClientV2` `chat`, `chat_stream`, `embed`, and
    `rerank` -- the methods live directly on the (Fern-generated) client
    classes. `chat_stream` is an inherently-streaming method; the async one is
    an async GENERATOR, and the patch preserves its no-await calling
    convention. Replay revives the typed models via the SDK's own lenient
    `construct_type`.

    Also patches legacy `Client`/`AsyncClient` `embed` and `rerank` --
    genuinely SEPARATE methods from V2's (confirmed: neither inherited nor
    shared), still the integration path for older agent code (e.g. LangChain's
    `CohereEmbeddings` historically wraps v1's `Client.embed`). v1's embed
    response shape depends on whether `embedding_types` was passed; see
    `_construct_cohere_v1_embed`. v1 `chat`/`chat_stream` are deliberately NOT
    covered here -- a deprecated endpoint, out of scope for this pass.
    """
    try:
        import cohere  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_cohere() requires the `cohere` package") from e

    undos: list[Callable[[], None]] = []
    sync_cls = getattr(cohere, "ClientV2", None)
    async_cls = getattr(cohere, "AsyncClientV2", None)

    chat_surface = _Surface(
        event_name="cohere.chat",
        revive=lambda d, kw: _construct_cohere("ChatResponse", d),
        supports_stream=False,  # streaming is chat_stream(), its own method
        has_raw=False,
    )
    stream_surface = _Surface(
        event_name="cohere.chat_stream",
        revive=lambda d, kw: d,  # stream-only surface: the plain path never runs
        revive_chunk=lambda c: _construct_cohere("StreamedChatResponseV2", c),
        stream_method=True,
        has_raw=False,
    )
    embed_surface = _Surface(
        event_name="cohere.embed",
        revive=lambda d, kw: _construct_cohere("EmbedByTypeResponse", d),
        supports_stream=False,
        has_raw=False,
    )
    rerank_surface = _Surface(
        event_name="cohere.rerank",
        revive=lambda d, kw: _construct_cohere("V2RerankResponse", d),
        supports_stream=False,
        has_raw=False,
    )
    for target, is_async in ((sync_cls, False), (async_cls, True)):
        mode = "async " if is_async else ""
        _install_surface(
            undos, target, "chat", chat_surface, is_async=is_async,
            gap=f"cohere {mode}chat",
        )
        _install_surface(
            undos, target, "chat_stream", stream_surface, is_async=is_async,
            gap=f"cohere {mode}chat_stream",
        )
        _install_surface(
            undos, target, "embed", embed_surface, is_async=is_async,
            gap=f"cohere {mode}embed",
        )
        _install_surface(
            undos, target, "rerank", rerank_surface, is_async=is_async,
            gap=f"cohere {mode}rerank",
        )

    # Legacy v1 API: Client/AsyncClient. embed/rerank are NOT shadowed as
    # instance attributes by v1's __init__ (only chat/chat_stream are, which
    # this patch deliberately skips), so a plain class-level install suffices
    # -- no __init__ rewrap needed here, unlike the V2 chat surfaces above.
    v1_sync_cls = getattr(cohere, "Client", None)
    v1_async_cls = getattr(cohere, "AsyncClient", None)
    v1_embed_surface = _Surface(
        event_name="cohere.v1.embed",
        revive=lambda d, kw: _construct_cohere_v1_embed(d),
        supports_stream=False,
        has_raw=False,
    )
    v1_rerank_surface = _Surface(
        event_name="cohere.v1.rerank",
        revive=lambda d, kw: _construct_cohere("RerankResponse", d),
        supports_stream=False,
        has_raw=False,
    )
    for target, is_async in ((v1_sync_cls, False), (v1_async_cls, True)):
        mode = "async " if is_async else ""
        _install_surface(
            undos, target, "embed", v1_embed_surface, is_async=is_async,
            gap=f"cohere v1 {mode}embed",
        )
        _install_surface(
            undos, target, "rerank", v1_rerank_surface, is_async=is_async,
            gap=f"cohere v1 {mode}rerank",
        )

    _check_revival_canary("cohere", "cohere.core.unchecked_base_model")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- mistral --------------------------------------------------------------------


def _mistral_modules() -> "tuple[Any, Any, Any]":
    """(chat_module, embeddings_module, models_module) across SDK layouts:
    mistralai>=2 nests everything under `mistralai.client.*` (the top level is
    a namespace package); 1.x was flat. Raises ImportError when neither
    layout resolves."""
    import importlib

    for base in ("mistralai.client", "mistralai"):
        try:
            chat = importlib.import_module(base + ".chat")
            emb = importlib.import_module(base + ".embeddings")
            models = importlib.import_module(base + ".models")
            return chat, emb, models
        except ImportError:
            continue
    raise ImportError("could not locate the mistralai chat/embeddings modules")


def _construct_mistral(type_name: str, data: Any) -> Any:
    """Recorded JSON -> a mistralai pydantic model (best effort). The SDK is
    plain pydantic v2 -- no Stainless-style lenient construct_type -- so
    revival is `model_validate` with the usual loud dict fallback."""
    if not isinstance(data, dict):
        return data
    try:
        _, _, models = _mistral_modules()
        return getattr(models, type_name).model_validate(data)
    except Exception:
        return _revive_fallback(f"mistral {type_name}", data)


def patch_mistral() -> Callable[[], None]:
    """Intercept the Mistral SDK (mistralai>=1). Returns an unpatch().

    Speakeasy layout: async variants are `*_async` METHODS on the same
    classes (no Async* twins), and `chat.stream()` is an inherently-streaming
    method (`stream_method=True`) rather than a stream=True kwarg. Covers
    `chat.complete`/`chat.stream` (+ `_async`) and `embeddings.create`
    (+ `_async`); replay revives the typed pydantic models.
    """
    try:
        chat_mod, emb_mod, models_mod = _mistral_modules()
    except ImportError as e:
        raise ImportError("patch_mistral() requires the `mistralai` package") from e

    undos: list[Callable[[], None]] = []
    chat_cls = getattr(chat_mod, "Chat", None)
    emb_cls = getattr(emb_mod, "Embeddings", None)

    complete_surface = _Surface(
        event_name="mistral.chat.complete",
        revive=lambda d, kw: _construct_mistral("ChatCompletionResponse", d),
        supports_stream=False,  # streaming is chat.stream(), its own method
        has_raw=False,
    )
    _install_surface(
        undos, chat_cls, "complete", complete_surface, is_async=False,
        gap="mistral chat.complete",
    )
    _install_surface(
        undos, chat_cls, "complete_async", complete_surface, is_async=True,
        gap="mistral chat.complete_async",
    )

    stream_surface = _Surface(
        event_name="mistral.chat.stream",
        revive=lambda d, kw: d,  # stream-only surface: the plain path never runs
        revive_chunk=lambda c: _construct_mistral("CompletionEvent", c),
        stream_method=True,
        has_raw=False,
    )
    _install_surface(
        undos, chat_cls, "stream", stream_surface, is_async=False,
        gap="mistral chat.stream",
    )
    _install_surface(
        undos, chat_cls, "stream_async", stream_surface, is_async=True,
        gap="mistral chat.stream_async",
    )

    embeddings_surface = _Surface(
        event_name="mistral.embeddings.create",
        revive=lambda d, kw: _construct_mistral("EmbeddingResponse", d),
        supports_stream=False,
        has_raw=False,
    )
    _install_surface(
        undos, emb_cls, "create", embeddings_surface, is_async=False,
        gap="mistral embeddings.create",
    )
    _install_surface(
        undos, emb_cls, "create_async", embeddings_surface, is_async=True,
        gap="mistral embeddings.create_async",
    )

    _check_type_canary("mistral", models_mod.__name__, "ChatCompletionResponse")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- openai-shaped SDKs (Groq, Together AI, Fireworks): Stainless clones of --
# -- the exact same architecture openai's own SDK uses -- Completions/       --
# -- AsyncCompletions (or ...Resource-suffixed), with_raw_response,          --
# -- <module>._models.construct_type(type_=, value=). Each patcher is a thin --
# -- instantiation of the SAME _Surface/_install_surface machinery already   --
# -- driving patch_openai(); only the module name, class-attribute naming,   --
# -- and response type paths differ per provider (confirmed by inspection,  --
# -- not assumed -- e.g. Together suffixes every resource class with        --
# -- "Resource" and Fireworks ships no embeddings module at all).            --


def _revive_groq(data: Any) -> Any:
    try:
        from groq.types.chat import ChatCompletion  # type: ignore[import-not-found]

        return _construct_stainless("groq", ChatCompletion, data)
    except Exception:
        return _revive_fallback("groq ChatCompletion", data)


def _revive_groq_chunk(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    try:
        from groq.types.chat import ChatCompletionChunk  # type: ignore[import-not-found]

        return _construct_stainless("groq", ChatCompletionChunk, data)
    except Exception:
        return _revive_fallback("groq ChatCompletionChunk", data)


def _revive_groq_embeddings(data: Any) -> Any:
    try:
        from groq.types import CreateEmbeddingResponse  # type: ignore[import-not-found]

        return _construct_stainless("groq", CreateEmbeddingResponse, data)
    except Exception:
        return _revive_fallback("groq CreateEmbeddingResponse", data)


def patch_groq() -> Callable[[], None]:
    """Intercept the Groq SDK (groq>=1). Returns an unpatch().

    Patches `Completions`/`AsyncCompletions` `.create` (incl. `stream=True`
    and `with_raw_response`) and `Embeddings`/`AsyncEmbeddings` `.create` --
    the exact same class/attribute names openai's own SDK uses, since Groq is
    a Stainless clone of it. Class-level, so any `Groq`/`AsyncGroq` client
    (any `base_url`) is covered.
    """
    try:
        import groq  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_groq() requires the `groq` package") from e

    undos: list[Callable[[], None]] = []
    completions_mod = groq.resources.chat.completions
    chat_create = _Surface(
        event_name="groq.chat.completions.create",
        revive=lambda d, kw: _revive_groq(d),
        revive_chunk=_revive_groq_chunk,
        dump_raw=_dump,
    )
    _install_surface(
        undos, completions_mod.Completions, "create", chat_create, is_async=False,
        gap="groq chat.completions.create",
    )
    _install_surface(
        undos, getattr(completions_mod, "AsyncCompletions", None), "create",
        chat_create, is_async=True, gap="groq chat.completions.create",
    )

    try:
        import importlib

        emb_mod = importlib.import_module("groq.resources.embeddings")
        embeddings_create = _Surface(
            event_name="groq.embeddings.create",
            revive=lambda d, kw: _revive_groq_embeddings(d),
            supports_stream=False,
            dump_raw=_dump,
        )
        _install_surface(
            undos, getattr(emb_mod, "Embeddings", None), "create", embeddings_create,
            is_async=False, gap="groq embeddings.create",
        )
        _install_surface(
            undos, getattr(emb_mod, "AsyncEmbeddings", None), "create", embeddings_create,
            is_async=True, gap="groq embeddings.create",
        )
    except ImportError:
        pass  # embeddings module absent: an old SDK, not a moved layout

    _check_revival_canary("groq", "groq._models")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


def _revive_together(data: Any) -> Any:
    try:
        from together.types.chat import ChatCompletion  # type: ignore[import-not-found]

        return _construct_stainless("together", ChatCompletion, data)
    except Exception:
        return _revive_fallback("together ChatCompletion", data)


def _revive_together_chunk(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    try:
        from together.types.chat import ChatCompletionChunk  # type: ignore[import-not-found]

        return _construct_stainless("together", ChatCompletionChunk, data)
    except Exception:
        return _revive_fallback("together ChatCompletionChunk", data)


def _revive_together_embeddings(data: Any) -> Any:
    try:
        from together.types import Embedding  # type: ignore[import-not-found]

        return _construct_stainless("together", Embedding, data)
    except Exception:
        return _revive_fallback("together Embedding", data)


def patch_together() -> Callable[[], None]:
    """Intercept the Together AI SDK (together>=1). Returns an unpatch().

    Patches `CompletionsResource`/`AsyncCompletionsResource` `.create` (incl.
    `stream=True` and `with_raw_response`) and `EmbeddingsResource`/
    `AsyncEmbeddingsResource` `.create` -- a Stainless clone like Groq, but
    with its own codegen's "Resource"-suffixed class names and its own
    embeddings response type (`Embedding`, not `CreateEmbeddingResponse`).
    """
    try:
        import together  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_together() requires the `together` package") from e

    undos: list[Callable[[], None]] = []
    completions_mod = together.resources.chat.completions
    chat_create = _Surface(
        event_name="together.chat.completions.create",
        revive=lambda d, kw: _revive_together(d),
        revive_chunk=_revive_together_chunk,
        dump_raw=_dump,
    )
    _install_surface(
        undos, getattr(completions_mod, "CompletionsResource", None), "create",
        chat_create, is_async=False, gap="together chat.completions.create",
    )
    _install_surface(
        undos, getattr(completions_mod, "AsyncCompletionsResource", None), "create",
        chat_create, is_async=True, gap="together chat.completions.create",
    )

    try:
        import importlib

        emb_mod = importlib.import_module("together.resources.embeddings")
        embeddings_create = _Surface(
            event_name="together.embeddings.create",
            revive=lambda d, kw: _revive_together_embeddings(d),
            supports_stream=False,
            dump_raw=_dump,
        )
        _install_surface(
            undos, getattr(emb_mod, "EmbeddingsResource", None), "create",
            embeddings_create, is_async=False, gap="together embeddings.create",
        )
        _install_surface(
            undos, getattr(emb_mod, "AsyncEmbeddingsResource", None), "create",
            embeddings_create, is_async=True, gap="together embeddings.create",
        )
    except ImportError:
        pass  # embeddings module absent: an old SDK, not a moved layout

    _check_revival_canary("together", "together._models")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


def _revive_fireworks(data: Any) -> Any:
    try:
        # NOT fireworks.types.CompletionCreateResponse -- that identically-named
        # top-level class is the *legacy /v1/completions* type (Choice.text,
        # no `message`); confirmed by reproduction that a real chat.completions
        # .create() cast_to's the *submodule* one, whose Choice has `message`.
        from fireworks.types.chat import CompletionCreateResponse  # type: ignore[import-not-found]

        return _construct_stainless("fireworks", CompletionCreateResponse, data)
    except Exception:
        return _revive_fallback("fireworks CompletionCreateResponse", data)


def _revive_fireworks_chunk(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    try:
        from fireworks.types.chat import ChatCompletionChunk  # type: ignore[import-not-found]

        return _construct_stainless("fireworks", ChatCompletionChunk, data)
    except Exception:
        return _revive_fallback("fireworks ChatCompletionChunk", data)


def patch_fireworks() -> Callable[[], None]:
    """Intercept the Fireworks AI SDK (fireworks-ai>=1.2). Returns an unpatch().

    Patches `CompletionsResource`/`AsyncCompletionsResource` `.create` (incl.
    `stream=True` and `with_raw_response`) -- a Stainless clone like Groq/
    Together, but with a sharp naming trap: `fireworks.types` exports a
    top-level `CompletionCreateResponse` for the legacy `/v1/completions`
    endpoint (`Choice.text`), while the real chat type of the same short
    name lives under `fireworks.types.chat` (`Choice.message`) -- confirmed
    by reproducing a real call and inspecting `cast_to`, not assumed from
    the top-level export. Ships no embeddings resource at all (chat-only
    coverage; there is nothing to try/except around).
    """
    try:
        import fireworks  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_fireworks() requires the `fireworks-ai` package") from e

    undos: list[Callable[[], None]] = []
    completions_mod = fireworks.resources.chat.completions
    chat_create = _Surface(
        event_name="fireworks.chat.completions.create",
        revive=lambda d, kw: _revive_fireworks(d),
        revive_chunk=_revive_fireworks_chunk,
        dump_raw=_dump,
    )
    _install_surface(
        undos, getattr(completions_mod, "CompletionsResource", None), "create",
        chat_create, is_async=False, gap="fireworks chat.completions.create",
    )
    _install_surface(
        undos, getattr(completions_mod, "AsyncCompletionsResource", None), "create",
        chat_create, is_async=True, gap="fireworks chat.completions.create",
    )

    _check_revival_canary("fireworks", "fireworks._models")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


# -- anthropic ----------------------------------------------------------------

# messages.stream()'s get_final_message() payload is captured as a terminal
# marker chunk appended to the recorded chunk list, so we never reimplement the
# SDK's event accumulator and never touch session.py's StreamRecorder.
_ANTHROPIC_FINAL_KEY = "__rewind_anthropic_final__"
_ANTHROPIC_RAW_TYPES = frozenset({
    "message_start", "content_block_start", "content_block_delta",
    "content_block_stop", "message_delta", "message_stop",
})


def _get(obj: Any, key: str) -> Any:
    """Attribute-or-key access: raw stream events are pydantic objects live but
    plain dicts once revived from a trace."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _event_text(event: Any) -> str | None:
    """The text carried by a content_block_delta/text_delta event, else None."""
    if _get(event, "type") != "content_block_delta":
        return None
    delta = _get(event, "delta")
    if _get(delta, "type") == "text_delta":
        text = _get(delta, "text")
        return text if isinstance(text, str) else None
    return None


def _split_anthropic_final(chunks: list[Any]) -> tuple[list[Any], Any]:
    """Split a recorded messages.stream() chunk list into (raw_events, final)
    where final is the get_final_message() payload dict (or None if the stream
    was recorded truncated / never reached the final)."""
    events: list[Any] = []
    final: Any = None
    for c in chunks:
        if isinstance(c, dict) and len(c) == 1 and _ANTHROPIC_FINAL_KEY in c:
            final = c[_ANTHROPIC_FINAL_KEY]
        else:
            events.append(c)
    return events, final


def _message_text(msg: Any) -> str:
    """Concatenated text of a Message's text content blocks. Works on a live
    Message (via model_dump) and on a replayed dict, so get_final_text() is
    symmetric across record and replay."""
    if hasattr(msg, "model_dump"):
        try:
            msg = msg.model_dump()
        except Exception:  # pragma: no cover - defensive
            return ""
    content = _get(msg, "content")
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if _get(block, "type") == "text":
            text = _get(block, "text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def _anthropic_final_or_raise(final: Any) -> Any:
    if final is None:
        raise DivergenceError(
            step=-1,
            reason=(
                "final message unavailable: the recorded messages.stream() was "
                "truncated (the caller aborted before completion). Re-record "
                "without aborting to replay get_final_message()."
            ),
        )
    return _revive_anthropic(None, final)


class _RecordingMessageStream:
    """Records a live anthropic MessageStream: the RAW wire events as they are
    pulled (via iteration or text_stream), plus a terminal final-message marker
    when get_final_message() is called. Symmetric with create(stream=True).

    Only the raw events are recorded -- the SDK's synthesized higher-level
    events (``text``/``input_json``/``thinking``/``citation``/``signature``)
    are derived from the raw stream and carry cumulative snapshots, so recording
    them would bloat the trace quadratically. Consequence: iterating a
    *replayed* messages.stream() yields the raw event sequence, not the
    synthesized events. The faithful accessors -- ``text_stream``,
    ``get_final_message()``, ``get_final_text()`` -- replay exactly; prefer them
    over branching on synthesized event types if you need offline replay."""

    def __init__(self, inner: Any, recorder: "StreamRecorder", dump: Callable[[Any], Any]) -> None:
        self._inner = inner
        self._recorder = recorder
        self._dump = dump
        self._final_recorded = False

    def _tap(self) -> Iterator[Any]:
        # Mirror RecordingStream.__next__: a pull that raises mid-stream must
        # finalize the recorder with the error (chunks + error marker in the
        # body), or the failure would be recorded as a plain truncation and
        # replay would silently END the stream where the live run RAISED.
        it = iter(self._inner)
        while True:
            try:
                event = next(it)
            except StopIteration:
                return
            except Exception as e:
                self._recorder.finalize(error=e)
                raise
            if _get(event, "type") in _ANTHROPIC_RAW_TYPES:
                self._recorder.add(self._dump(event))
            yield event

    def __iter__(self) -> Iterator[Any]:
        return self._tap()

    @property
    def text_stream(self) -> Iterator[str]:
        for event in self._tap():
            text = _event_text(event)
            if text is not None:
                yield text

    def until_done(self) -> None:
        for _ in self._tap():
            pass

    def get_final_message(self) -> Any:
        self.until_done()  # drain + record any remaining raw events
        final = self._inner.get_final_message()
        if not self._final_recorded:
            self._final_recorded = True
            self._recorder.add({_ANTHROPIC_FINAL_KEY: self._dump(final)})
        return final

    def get_final_text(self) -> str:
        # Drain + record via get_final_message, then derive the text -- so the
        # recording is complete and replay serves the same text.
        return _message_text(self.get_final_message())

    @property
    def response(self) -> Any:
        return getattr(self._inner, "response", None)

    def close(self) -> None:
        self._recorder.finalize(truncated=not self._final_recorded)
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()


class _ReplayMessageStream:
    """Serves a recorded messages.stream() offline: revived raw events for
    iteration/text_stream, and the recorded final for get_final_message().
    A recorded mid-stream error replays after the consumed events -- raised via
    make_replayed_error so it is catchable as the original provider class."""

    def __init__(
        self, events: list[Any], final: Any,
        error: "dict[str, Any] | None" = None, step: int = -1,
    ) -> None:
        self._events = events
        self._final = final
        self._error = error
        self._step = step
        self._raised = False

    def __iter__(self) -> Iterator[Any]:
        for e in self._events:
            yield e
        if self._error is not None and not self._raised:
            self._raised = True  # raise once across iterations, like ReplayStream
            raise make_replayed_error(self._error, self._step)

    @property
    def text_stream(self) -> Iterator[str]:
        for event in self:  # through __iter__, so a recorded error replays here too
            text = _event_text(event)
            if text is not None:
                yield text

    def until_done(self) -> None:
        for _ in self:
            pass

    def get_final_message(self) -> Any:
        if self._final is None and self._error is not None:
            # Live get_final_message() drains the stream and hits the error;
            # replay must raise the same (original-class) exception, not a
            # misleading "caller aborted" DivergenceError.
            raise make_replayed_error(self._error, self._step)
        return _anthropic_final_or_raise(self._final)

    def get_final_text(self) -> str:
        return _message_text(self.get_final_message())

    @property
    def response(self) -> Any:
        return None

    def close(self) -> None:
        pass


class _AsyncRecordingMessageStream:
    """Async twin of `_RecordingMessageStream`."""

    def __init__(self, inner: Any, recorder: "StreamRecorder", dump: Callable[[Any], Any]) -> None:
        self._inner = inner
        self._recorder = recorder
        self._dump = dump
        self._final_recorded = False

    async def _tap(self) -> AsyncIterator[Any]:
        # See the sync _tap: record a mid-stream error, don't drop it.
        it = self._inner.__aiter__()
        while True:
            try:
                event = await it.__anext__()
            except StopAsyncIteration:
                return
            except Exception as e:
                self._recorder.finalize(error=e)
                raise
            if _get(event, "type") in _ANTHROPIC_RAW_TYPES:
                self._recorder.add(self._dump(event))
            yield event

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._tap()

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            async for event in self._tap():
                text = _event_text(event)
                if text is not None:
                    yield text

        return gen()

    async def until_done(self) -> None:
        async for _ in self._tap():
            pass

    async def get_final_message(self) -> Any:
        await self.until_done()
        final = await self._inner.get_final_message()
        if not self._final_recorded:
            self._final_recorded = True
            self._recorder.add({_ANTHROPIC_FINAL_KEY: self._dump(final)})
        return final

    async def get_final_text(self) -> str:
        return _message_text(await self.get_final_message())

    @property
    def response(self) -> Any:
        return getattr(self._inner, "response", None)

    async def close(self) -> None:
        self._recorder.finalize(truncated=not self._final_recorded)
        close = getattr(self._inner, "close", None)
        if callable(close):
            res = close()
            if inspect.isawaitable(res):
                await res


class _AsyncReplayMessageStream:
    """Async twin of `_ReplayMessageStream`."""

    def __init__(
        self, events: list[Any], final: Any,
        error: "dict[str, Any] | None" = None, step: int = -1,
    ) -> None:
        self._events = events
        self._final = final
        self._error = error
        self._step = step
        self._raised = False

    def __aiter__(self) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            for e in self._events:
                yield e
            if self._error is not None and not self._raised:
                self._raised = True
                raise make_replayed_error(self._error, self._step)

        return gen()

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            async for event in self:  # through __aiter__: recorded errors replay
                text = _event_text(event)
                if text is not None:
                    yield text

        return gen()

    async def until_done(self) -> None:
        async for _ in self:
            pass

    async def get_final_message(self) -> Any:
        if self._final is None and self._error is not None:
            raise make_replayed_error(self._error, self._step)
        return _anthropic_final_or_raise(self._final)

    async def get_final_text(self) -> str:
        return _message_text(await self.get_final_message())

    @property
    def response(self) -> Any:
        return None

    async def close(self) -> None:
        pass


class _AnthropicStreamManager:
    """Wraps `Messages.stream(...)`: decides record/replay/passthrough at
    __enter__ (matching the SDK's lazy request firing) and hands back a
    recording/replay/real MessageStream."""

    def __init__(self, make_real: Callable[[], Any], request: Any, name: str) -> None:
        self._make_real = make_real
        self._request = request
        self._name = name
        self._mode = "passthrough"
        self._real_mgr: Any = None
        self._stream: Any = None

    def __enter__(self) -> Any:
        handled = stream_intercept("llm", self._name, self._request)
        if handled is None:
            self._mode = "passthrough"
            self._real_mgr = self._make_real()
            return self._real_mgr.__enter__()
        tag, payload = handled
        if tag == "replay":
            self._mode = "replay"
            events, final = _split_anthropic_final(_stream_chunks(payload, self._name))
            return _ReplayMessageStream(
                [_revive_anthropic_chunk(c) for c in events], final,
                error=_stream_error(payload), step=_stream_step(payload),
            )
        self._mode = "record"
        try:
            self._real_mgr = self._make_real()
            real_stream = self._real_mgr.__enter__()
        except BaseException as e:
            # The stream never opened (rate limit, auth, connection reset).
            # Finalize the reserved event as an error AT OPEN, exactly like
            # every other record path (_build_sync_wrapper, _build_async_wrapper,
            # _RecordStreamingCM.__enter__): replay then raises at stream-open
            # too, so an agent's `except RateLimitError: use_fallback()` takes
            # the same branch it did live. Without this the recorder is left
            # pending and Session.close() finalizes it as an empty SUCCESSFUL
            # stream -- silently flipping the agent onto the happy path on
            # replay and losing the exception from the trace entirely.
            # BaseException, not Exception: a cancelled/timed-out open must
            # record its reserved seq rather than leave a hole.
            payload.finalize(error=e, at_open=True)
            raise
        self._stream = _RecordingMessageStream(real_stream, payload, _dump_chunk)
        return self._stream

    def __exit__(self, *exc: Any) -> Any:
        if self._mode == "passthrough":
            return self._real_mgr.__exit__(*exc)
        if self._mode == "record":
            self._stream.close()
            return self._real_mgr.__exit__(*exc)
        return None


class _AsyncAnthropicStreamManager:
    """Async twin of `_AnthropicStreamManager`."""

    def __init__(self, make_real: Callable[[], Any], request: Any, name: str) -> None:
        self._make_real = make_real
        self._request = request
        self._name = name
        self._mode = "passthrough"
        self._real_mgr: Any = None
        self._stream: Any = None

    async def __aenter__(self) -> Any:
        handled = stream_intercept("llm", self._name, self._request)
        if handled is None:
            self._mode = "passthrough"
            self._real_mgr = self._make_real()
            return await self._real_mgr.__aenter__()
        tag, payload = handled
        if tag == "replay":
            self._mode = "replay"
            events, final = _split_anthropic_final(_stream_chunks(payload, self._name))
            return _AsyncReplayMessageStream(
                [_revive_anthropic_chunk(c) for c in events], final,
                error=_stream_error(payload), step=_stream_step(payload),
            )
        self._mode = "record"
        try:
            self._real_mgr = self._make_real()
            real_stream = await self._real_mgr.__aenter__()
        except BaseException as e:
            # See _AnthropicStreamManager.__enter__: a failed open must be
            # recorded as an at-open error, not left to close() as an empty
            # successful stream.
            payload.finalize(error=e, at_open=True)
            raise
        self._stream = _AsyncRecordingMessageStream(real_stream, payload, _dump_chunk)
        return self._stream

    async def __aexit__(self, *exc: Any) -> Any:
        if self._mode == "passthrough":
            return await self._real_mgr.__aexit__(*exc)
        if self._mode == "record":
            await self._stream.close()
            return await self._real_mgr.__aexit__(*exc)
        return None


def _patch_anthropic_stream(
    anthropic: Any,
    messages_mod: Any,
    undos: list[Callable[[], None]],
    *,
    stream_name: str = "anthropic.messages.stream",
    gap_key: str = "anthropic:messages.stream",
    label: str = "messages.stream()",
) -> None:
    """Patch `Messages.stream`/`AsyncMessages.stream` (the context-manager
    helper) so it records/replays offline. A no-op if the SDK lacks the method.
    Both stream() methods are SYNC (the async-ness lives in the manager), and
    neither internally calls create(), so patching them never double-records.

    Parameterized by namespace so the BETA `beta.messages.stream` gets the same
    treatment: it builds its request through `self._post` directly, so the
    class-level `create` patch does not reach it (see `_patch_anthropic_beta`).
    """
    sync_target = getattr(messages_mod, "Messages", None)
    if sync_target is None:
        return
    if not hasattr(sync_target, "stream"):
        _warn_patch_gap(
            gap_key,
            f"could not hook anthropic {label}: the installed SDK "
            f"does not expose it on Messages, so the stream() helper will run "
            f"live, unrecorded. The SDK layout moved -- check for a newer "
            f"rewind release.",
        )
    if hasattr(sync_target, "stream"):

        def _build_stream(original: Any) -> Any:
            @functools.wraps(original)
            def patched_stream(self: Any, *args: Any, **kwargs: Any) -> Any:
                request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
                return _AnthropicStreamManager(
                    lambda: original(self, *args, **kwargs), request, stream_name
                )

            return patched_stream

        undos.append(_install_patch(sync_target, "stream", _build_stream))

    atarget = getattr(messages_mod, "AsyncMessages", None)
    if atarget is not None and not hasattr(atarget, "stream"):
        # The sync twin warns above; without this an SDK that moved only the
        # async method would go unrecorded with no diagnostic at all.
        _warn_patch_gap(
            gap_key + ":async",
            f"could not hook anthropic {label} on AsyncMessages: async "
            f"stream() calls will run live, unrecorded. The SDK layout moved "
            f"-- check for a newer rewind release.",
        )
    if atarget is not None and hasattr(atarget, "stream"):

        def _build_astream(original: Any) -> Any:
            @functools.wraps(original)
            def patched_astream(self: Any, *args: Any, **kwargs: Any) -> Any:
                request = {"args": list(args), "kwargs": _clean_kwargs(kwargs)}
                return _AsyncAnthropicStreamManager(
                    lambda: original(self, *args, **kwargs), request, stream_name
                )

            return patched_astream

        undos.append(_install_patch(atarget, "stream", _build_astream))


def patch_anthropic() -> Callable[[], None]:
    """Intercept the Anthropic `messages` API. Returns an unpatch().

    Patches `Messages.create`/`AsyncMessages.create` (both `stream=True` and
    non-stream) at the class level, plus the `messages.stream(...)` context-
    manager helper (recorded under a distinct event name). `stream=True` calls
    are recorded as their raw-event chunk sequence and replayed as a fake
    stream of revived `Raw*StreamEvent` objects.
    """
    try:
        import anthropic  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_anthropic() requires the `anthropic` package") from e

    undos: list[Callable[[], None]] = []
    messages_mod = anthropic.resources.messages
    messages_create = _Surface(
        event_name="anthropic.messages.create",
        revive=lambda d, kw: _revive_anthropic(anthropic, d),
        revive_chunk=_revive_anthropic_chunk,
        dump_raw=_dump,
    )
    _install_surface(
        undos, messages_mod.Messages, "create", messages_create, is_async=False,
        gap="anthropic messages.create",
    )
    _install_surface(
        undos, getattr(messages_mod, "AsyncMessages", None), "create",
        messages_create, is_async=True, gap="anthropic messages.create",
    )

    # `messages.parse` (structured output) builds its request through _post
    # directly rather than delegating to create(), so the class-level create
    # patch does not reach it -- unpatched it recorded nothing and replayed
    # LIVE. Never streams.
    messages_parse = _Surface(
        event_name="anthropic.messages.parse",
        revive=lambda d, kw: _revive_anthropic_parsed(d),
        dump_raw=_dump_response,
        dump_response=_dump_response,
        supports_stream=False,
    )
    _install_surface(
        undos, messages_mod.Messages, "parse", messages_parse, is_async=False,
        gap="anthropic messages.parse (structured output)",
    )
    _install_surface(
        undos, getattr(messages_mod, "AsyncMessages", None), "parse",
        messages_parse, is_async=True,
        gap="anthropic messages.parse (structured output)",
    )

    _patch_anthropic_stream(anthropic, messages_mod, undos)
    _patch_anthropic_beta(anthropic, undos)
    _check_revival_canary("anthropic", "anthropic._models")

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


def _patch_anthropic_beta(anthropic: Any, undos: list[Callable[[], None]]) -> None:
    """Patch `client.beta.messages.create` -- the **beta Messages namespace**.

    pydantic-ai (and, increasingly, other frameworks) call `beta.messages.create`
    BY DEFAULT, not `messages.create`. It reaches the network on a separate path,
    so without this a real Claude agent records ZERO events and every call goes
    live on replay. Recorded under `anthropic.beta.messages.create`; revives the
    `BetaMessage` via the SDK's lenient constructor and records with
    `exclude_unset` -- mirroring `_patch_openai_responses` (the OpenAI analog).
    No-op on SDKs without the beta namespace (guarded by import/attr)."""
    try:
        import importlib

        beta_mod = importlib.import_module("anthropic.resources.beta.messages")
    except Exception:
        return
    beta_create = _Surface(
        event_name="anthropic.beta.messages.create",
        revive=lambda d, kw: _revive_anthropic_beta(d),
        revive_chunk=_revive_anthropic_beta_chunk,
        dump_raw=_dump_response,
        dump_response=_dump_response,
    )
    # The beta module imported: a missing class/method here is a moved layout
    # (module absence -- an old SDK -- already returned above, silently).
    _install_surface(
        undos, getattr(beta_mod, "Messages", None), "create",
        beta_create, is_async=False, gap="anthropic beta.messages.create",
    )
    _install_surface(
        undos, getattr(beta_mod, "AsyncMessages", None), "create",
        beta_create, is_async=True, gap="anthropic beta.messages.create",
    )

    # `beta.messages.parse` -- same _post-not-create story as the non-beta twin.
    beta_parse = _Surface(
        event_name="anthropic.beta.messages.parse",
        revive=lambda d, kw: _revive_anthropic_parsed(d, beta=True),
        dump_raw=_dump_response,
        dump_response=_dump_response,
        supports_stream=False,
    )
    _install_surface(
        undos, getattr(beta_mod, "Messages", None), "parse",
        beta_parse, is_async=False, gap="anthropic beta.messages.parse",
    )
    _install_surface(
        undos, getattr(beta_mod, "AsyncMessages", None), "parse",
        beta_parse, is_async=True, gap="anthropic beta.messages.parse",
    )

    # `beta.messages.stream()` -- the context-manager helper. It does NOT route
    # through create() (it builds the request via _post itself), so the create
    # patch above leaves it completely unintercepted: it recorded ZERO events,
    # emitted no warning, and went to the LIVE NETWORK on every replay. Same
    # manager as the non-beta helper, under its own event name.
    _patch_anthropic_stream(
        anthropic, beta_mod, undos,
        stream_name="anthropic.beta.messages.stream",
        gap_key="anthropic:beta.messages.stream",
        label="beta.messages.stream()",
    )


# -- mcp (Model Context Protocol) ---------------------------------------------


def patch_mcp() -> Callable[[], None]:
    """Intercept MCP tool-server calls on `mcp.ClientSession`. Returns an
    unpatch().

    Patches the async `call_tool` (recorded as a `tool` event), plus
    `list_tools` (`tool`) and `read_resource` (`memory`) when present. A
    `CallToolResult(isError=True)` is a NORMAL return value the agent inspects,
    so it is recorded in the response body and revived on replay -- never
    mapped to `Event.error` (that would raise on replay and diverge from live).
    A protocol-level `McpError` that is genuinely *raised* flows through the
    normal error path and replays as a `ReplayedError`.
    """
    try:
        import mcp  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("patch_mcp() requires the `mcp` package") from e

    session_cls = getattr(mcp, "ClientSession", None)
    if session_cls is None:  # some versions only expose the deep path
        from mcp.client.session import ClientSession  # type: ignore[import-not-found]

        session_cls = ClientSession

    undos: list[Callable[[], None]] = []

    def _build_call_tool(original: Any) -> Any:
        @functools.wraps(original)
        async def patched_call_tool(
            self: Any, name: str, arguments: Any = None, *args: Any, **kwargs: Any
        ) -> Any:
            # name/arguments bound explicitly so positional and keyword calls
            # normalize to the same request; extra runtime args
            # (read_timeout_seconds, progress_callback) are forwarded to the
            # original -- positionally OR by keyword -- but excluded from the
            # recorded/fingerprinted request.
            request = {"name": name, "arguments": arguments}
            result = await intercept_async(
                "tool", "mcp.call_tool", request,
                lambda: original(self, name, arguments, *args, **kwargs),
            )
            if isinstance(result, dict):
                result = _revive_mcp("CallToolResult", result)
            return result

        return patched_call_tool

    undos.append(_install_patch(session_cls, "call_tool", _build_call_tool))

    if hasattr(session_cls, "list_tools"):

        def _build_list_tools(original: Any) -> Any:
            @functools.wraps(original)
            async def patched_list_tools(
                self: Any, cursor: Any = None, *args: Any, **kwargs: Any
            ) -> Any:
                request = {"cursor": cursor}
                result = await intercept_async(
                    "tool", "mcp.list_tools", request,
                    lambda: original(self, cursor, *args, **kwargs),
                )
                if isinstance(result, dict):
                    result = _revive_mcp("ListToolsResult", result)
                return result

            return patched_list_tools

        undos.append(_install_patch(session_cls, "list_tools", _build_list_tools))

    if hasattr(session_cls, "read_resource"):

        def _build_read_resource(original: Any) -> Any:
            @functools.wraps(original)
            async def patched_read_resource(
                self: Any, uri: Any, *args: Any, **kwargs: Any
            ) -> Any:
                # uri is a pydantic AnyUrl live; normalize to str so the request
                # is JSON-able (no LossySerializationWarning) and fingerprints
                # stably.
                request = {"uri": str(uri)}
                result = await intercept_async(
                    "memory", "mcp.read_resource", request,
                    lambda: original(self, uri, *args, **kwargs),
                )
                if isinstance(result, dict):
                    result = _revive_mcp("ReadResourceResult", result)
                return result

            return patched_read_resource

        undos.append(_install_patch(session_cls, "read_resource", _build_read_resource))

    def unpatch() -> None:
        for undo in reversed(undos):
            undo()

    return unpatch


_PATCHERS: dict[str, Callable[[], Callable[[], None]]] = {
    "openai": patch_openai,
    "litellm": patch_litellm,
    "anthropic": patch_anthropic,
    "mistral": patch_mistral,
    "cohere": patch_cohere,
    "gemini": patch_gemini,
    "groq": patch_groq,
    "together": patch_together,
    "fireworks": patch_fireworks,
    "mcp": patch_mcp,
}


def auto_patch(*providers: str) -> Callable[[], None]:
    """Patch the named providers (default: every one that is installed).

    Explicitly named providers raise ImportError when missing; the
    no-argument form silently skips SDKs that aren't installed. Returns a
    single unpatch() restoring everything this call changed.
    """
    names = providers or tuple(_PATCHERS)
    for n in names:  # validate all names BEFORE installing anything
        if n not in _PATCHERS:
            raise ValueError(f"unknown provider {n!r}; known: {sorted(_PATCHERS)}")
    undos: list[Callable[[], None]] = []

    def _rollback() -> None:
        for undo in reversed(undos):
            undo()

    for n in names:
        try:
            undos.append(_PATCHERS[n]())
        except ImportError:
            if providers:  # explicitly requested -> roll back, then fail loudly
                _rollback()
                raise
        except BaseException:  # a patcher failed unexpectedly -> don't leak patches
            _rollback()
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
