# Design: xAI (Grok) recording (deferred — not yet implemented)

Status: **design only**, agreed 2026-07. Deferred deliberately: `xai-sdk` is
gRPC/protobuf-based and stateful, unlike every other provider `_Surface`
currently covers (all HTTP/JSON, all request-in-call-arguments). It needs a
real mechanism extension, not just another `_Surface` instantiation — this
doc is that design, to be built later.

## Why xAI doesn't fit the existing `_Surface` shape

Three separate divergences from every provider patched so far, each
confirmed by reading the installed `xai-sdk` (1.17.0) source directly:

1. **The wire-level choke point is per-instance, not class-level.**
   `xai_sdk.proto.v6.chat_pb2_grpc.ChatStub.__init__(self, channel)` binds
   every RPC (`GetCompletion`, `GetCompletionChunk`, `StartDeferredCompletion`,
   …) as an instance attribute via `channel.unary_unary(...)` /
   `channel.unary_stream(...)`. There is no `ChatStub.GetCompletion` class
   attribute for `_install_surface` to replace — the same "construction-order
   trap" shape as Cohere's `chat`/`chat_stream` rebinding and Groq/Together's
   `with_raw_response` wrappers, except here it applies to *every* RPC with
   no escape hatch (no `http_client=`-style injection on `Client.__init__`
   either — `BaseClient.__init__` only takes gRPC channel params: `api_host`,
   `channel_options`, `use_insecure_channel`).

2. **But one layer up, there IS a clean class-level patch point.**
   `xai_sdk.sync.chat.Chat.sample(self) -> Response` and
   `Chat.stream(self) -> Iterator[tuple[Response, Chunk]]` (mirrored by
   `xai_sdk.aio.chat.Chat.sample`/`.stream`) are ordinary `def` methods on the
   `Chat` class itself — not instance-rebound. `Chat.sample`'s body is just
   `self._stub.GetCompletion(self._make_request(1))` wrapped in tracing and
   response-object construction. Patching `Chat.sample`/`Chat.stream` at the
   class level with `_install_surface` (exactly like every other provider)
   works: every `Chat` instance (however constructed via
   `client.chat.create(...)`) shares the patched method through normal
   attribute lookup. **This is the correct patch point** — not
   `Client.chat.create()` (a pure local builder, no RPC at all) and not the
   gRPC stub (no shared choke point to hook).

3. **The request isn't in the call arguments — it's accumulated instance
   state.** `sample()`/`stream()` take no arguments; `self` is the only
   input. The actual request is built by `BaseChat._make_request(n)`, which
   does `request.CopyFrom(self._proto)` — `self._proto` is a
   `chat_pb2.GetCompletionsRequest` mutated in place by every prior
   `chat.append(...)` call (and seeded by `client.chat.create(model=...,
   messages=[...], **settings)`). **This is the real mechanism gap.**
   `_Surface`'s fingerprint/record path today is built around `(args,
   kwargs)` passed to the patched call; here the meaningful "request" lives
   on `self` at call time, not in the (empty) argument list. Supporting this
   cleanly needs either (a) a `_Surface` extension — a
   `request_from_self: Callable[[Any], Any] | None` hook that, when set,
   builds the fingerprinted request from `self` instead of `kwargs` — or (b)
   a bespoke wrapper for this one provider that reads `self._proto` and
   folds it into the existing record/replay/fingerprint core directly,
   bypassing `_install_surface`'s generic argument handling. (a) is
   preferable if any other future provider turns out to share this
   stateful-builder shape; until then it's a one-off.

## Response handling: protobuf, not pydantic/dataclass

`Response.__init__(self, response: chat_pb2.GetChatCompletionResponse, index)`
and `Chunk` both wrap raw protobuf messages, not pydantic models or
dataclasses — the only two shapes `to_jsonable()`/`from_jsonable()` handle
today. Needed: a protobuf branch using
`google.protobuf.json_format.MessageToDict(proto_msg, preserving_proto_field_name=True)`
for recording and `ParseDict(data, TargetMessageClass())` for revival, then
re-wrapping in `Response(parsed_pb, index)` / `Chunk(parsed_pb, index)`
before returning to the caller. `GetCompletionChunk` streams chunks
(`Iterator[tuple[Response, Chunk]]`) — same `RecordingStream`/`ReplayStream`
pattern used everywhere else applies once each chunk is jsonable.

Volatile fields: need to check whether xAI's response protos carry a
request-id/timestamp-shaped field analogous to Bedrock's
`ResponseMetadata.RequestId`; if so the existing `normalize=` hook is the
documented remedy, not a new mechanism.

## Testing plan

Because the patch point is `Chat.sample`/`Chat.stream` (above the stub, not
the wire), tests don't need a real gRPC server for the *mechanism* to work —
same shape as any other provider's `_install_surface` test. But the record
leg's *first* call still has to produce a real (or realistic) protobuf
response without hitting the live xAI API, so the gRPC layer needs faking
for that one call, same role `httpx.MockTransport` plays for every HTTP
provider. Two options, in order of preference (matching this project's
"real SDK over fakes" bar — see `[[real-sdk-testing-catches-more]]`):

1. **A real local `grpc.Server`** serving a minimal `ChatServicer` fake over
   an in-process/insecure-local channel, with the real `xai_sdk.Client`
   pointed at it (`api_host="localhost:<port>", use_insecure_channel=True`).
   Exercises the real stub, real (de)serialization, real streaming — closest
   thing to a real integration test without live credentials. Preferred.
2. **Stub-level monkeypatching** (`ChatStub.GetCompletion =
   lambda req: <canned protobuf>`, applied to the instance *after*
   `patch_xai()` and client construction, same construction-order rule as
   Cohere/Groq/Together) as a lighter fallback where standing up a real
   server is impractical.

Poison-on-replay: whichever fake serves the record leg, assert it raises (or
track a call-count) if invoked during the replay leg — proves replay never
reaches the stub/server, mirroring every other provider's poison pattern.

## Scope estimate & prerequisites

Rough estimate, larger than any provider shipped so far because of the two
genuine new mechanisms (self-state fingerprinting + protobuf jsonable
support), not just a new instantiation of existing ones: ~150 lines for the
`_Surface` `request_from_self` extension (or bespoke wrapper) + ~100 lines
for protobuf MessageToDict/ParseDict support in `to_jsonable`/`from_jsonable`
+ ~150 lines for `patch_xai()` itself (sync + async `Chat.sample`/`.stream`)
+ ~250-300 lines of tests (incl. the local grpc.Server fixture). Requires
`xai-sdk` as a dev-only extra; floor not yet bisected (1.0.0 through 1.17.0
all exist on PyPI as of 2026-07 — a straight 1.x line, no legacy-generation
split the way fireworks-ai had — so bisection when the time comes should be
quick: check whether `Chat.sample`/`.stream`'s current shape and
`_make_request` go back to 1.0.0 or moved at some point in between).

## Explicitly out of scope until then

`sample_batch`/`stream_batch`/`defer`/`defer_batch`/`compact_context` (seen
on `xai_sdk.aio.chat.Chat` — batch and deferred-completion variants beyond
the two core sync-shaped calls); `files`/`image`/`video`/`search` resources
under the same `Client`; management-API surface
(`management_api_key`/`management_api_host`) — none of these are LLM-call
recording and are out of scope for this design entirely, not just deferred.
