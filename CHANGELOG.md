# Changelog

## Unreleased

## 0.8.0 (2026-07-27)

A fix-only release, cut as a MINOR bump rather than a patch because one of
the fixes changes an on-disk contract: the decorated-method fix below alters
the fingerprint of any `@rewind.llm`/`@rewind.tool`/`@rewind.memory`-decorated
**method**, so traces of decorated methods recorded with 0.7.0 or earlier must
be re-recorded. Traces of plain decorated functions, and all provider-patch
traces, are unaffected.

- Fix (**data loss**): `rewind compact <trace> -o <same path>` **destroyed the
  trace**. `gzip.open(out, "wb")` truncates the output before a byte of the
  input is read, so the result was a 29-byte gzip of nothing -- and because
  the before/after sizes are `stat()`ed AFTER the write, it printed
  `run.rewind (29 B) -> run.rewind (29 B), 1.0x smaller` and exited 0. The
  trace was unrecoverable, from the one command in the CLI that writes.
  Guarded with `os.path.samefile`, not string equality: `-o
  /abs/path/to/run.rewind` from that directory is the same file spelled
  differently and destroyed it too. Separately, `-o` silently overwrote ANY
  existing file (including another valid trace); it now refuses unless
  `--force` is passed.
- Fix (**silent replay divergence**): an Anthropic `messages.stream()` that
  failed at OPEN (rate limit, auth, connection reset) was recorded as a
  *successful empty stream*. `_AnthropicStreamManager.__enter__` called the
  real `__enter__()` with no `try/except`, so the unfinalized `StreamRecorder`
  fell through to `Session.close()`, which finalizes pending streams as
  `truncated=True` -- a non-error event with `error=None`. On replay the agent
  therefore did NOT get its exception: an agent written as `except
  RateLimitError: use_fallback_model()` took the FALLBACK branch live and the
  PRIMARY branch on replay, returning empty text, with the recorded exception
  missing from the trace entirely (so `rewind diff` and the TUI showed a clean
  run). Both the sync and async managers now `finalize(error=e,
  at_open=True)`, matching the five sibling record paths that already did.
  `tests/test_error_recovery.py` covered the mid-iteration stream error but
  not the open.
- Fix (**live network during replay**): `client.beta.messages.stream(...)`,
  `client.messages.parse(...)`, and `client.beta.messages.parse(...)` were
  never patched. Each builds its request through `self._post` directly rather
  than delegating to `create`, so the class-level `create` patch did not reach
  them: they recorded ZERO events, emitted no `PatchGapWarning`, and hit the
  LIVE NETWORK on every "offline" replay. The non-beta `stream()` twin was
  patched; the beta one simply was not. All three surfaces are now installed
  (`anthropic.beta.messages.stream`, `anthropic.messages.parse`,
  `anthropic.beta.messages.parse`), reviving through a new
  `_revive_anthropic_parsed`. `_patch_anthropic_stream` is now parameterized
  by namespace so the two stream helpers cannot drift again, and it warns when
  only the ASYNC `stream` is missing (previously only the sync twin warned).
- Fix: **blob externalization (v2) was invisible to every read-side path.**
  `from_jsonable(..., blobs=...)` was wired into replay delivery but nowhere
  else, so a trace recorded with `externalize=N` broke three things at once:
  `match="fuzzy"` compared incoming payloads against the `{"__rewind_blob__":
  {"sha256": ...}}` MARKER (a 99.8%-identical 14 KB prompt scored 0.06 and
  raised a spurious `DivergenceError` -- failing exactly on the drift case
  fuzzy exists to absorb); `rewind diff` reported divergence and exit 1
  between an externalized and a plain recording OF THE SAME RUN, breaking the
  documented CI gate; and `rewind show -v` / `render_step` / the TUI detail
  pane printed sha markers where the prompt should be. New
  `trace.resolve_blobs()` is the exact inverse of `externalize_blobs` --
  restoring the payload to the shape it would have had inline, bytes markers
  included -- so matching, diffing, and display can all treat a v2 trace like
  a v1 one. Deliberately NOT `from_jsonable`, which also revives bytes markers
  to real `bytes`: correct when serving a response to the agent, wrong here,
  where the incoming side still carries markers and any asymmetry registers as
  a spurious difference. Unreadable blobs leave the marker in place rather
  than raising, so a viewer never crashes on a trace whose `.blobs/` directory
  went missing (replay still fails loudly).
- Fix: **a decorated METHOD recorded its receiver**, so replaying an unchanged
  program diverged. `@rewind.llm`/`@rewind.tool`/`@rewind.memory` put `self`
  into the request; replay deliberately does not execute the body, so state
  the body would have mutated never advanced -- and that frozen state was part
  of the NEXT call's fingerprint. Recording `a.step("one"); a.step("two")` on
  a dataclass agent that appends to `self.history`, then replaying the
  byte-identical program, raised `DivergenceError` at step 1 with the
  misleading hint "the agent code or prompt likely changed since this trace
  was recorded". It had not. Serializing the receiver also wrote every
  instance attribute to disk, api keys included. A first parameter named
  `self`/`cls` is now recorded as `{"__rewind_receiver__": "<ClassName>"}`:
  process-stable, immune to mutation, and still distinct per class so
  identity matching keeps two classes' calls separable. Plain functions are
  unaffected. Note this CHANGES the fingerprint of any decorated method, so
  traces recorded with an older rewind must be re-recorded -- there was no
  working usage to break (the second call always diverged), and not one
  method was decorated anywhere in `tests/`, `examples/`, or `docs/` while
  `docs/api-reference.md` advertises "wrap any sync or async callable".
- Fix (performance): `match="fuzzy"` was unusable on realistic prompts.
  `lexical_similarity` fed whole payloads to `difflib.SequenceMatcher(...,
  autojunk=False)`, which is quadratic with the short-circuit heuristic
  deliberately off -- one 40 KB comparison measured **17.7 seconds**, and
  fuzzy matching runs up to `window` of them per call, so a multi-step replay
  effectively hung. The quadratic half now compares a bounded head+tail sample
  (2000 chars; prompts share a long boilerplate head and drift at the tail, so
  both ends are where the signal is) while the linear token-Jaccard half still
  reads the full text. Same case: 17.7 s -> 59 ms, blended score 0.8556 ->
  0.8541. `autojunk=False` is kept: on long prose autojunk discards any
  character appearing in >1% of the string, which wildly inflates the ratio.
- Fix: `ReplayedError` and `DivergenceError` could not be pickled or copied.
  Both take custom `__init__` signatures but left `args` as the single
  rendered message, so pickle's default exception reduction called
  `cls(<one string>)` and raised `TypeError: __init__() missing 2 required
  positional arguments`. An agent fanning sub-agents over a
  `ProcessPoolExecutor` got that cryptic error at the parent instead of the
  `DivergenceError` this library calls the product. Both now define
  `__reduce__`; a synthetic `Replayed_<Base>` subclass (built at runtime, so
  unresolvable by name in a receiving process) degrades to plain
  `ReplayedError` with its type/message/step intact.
- Tests: `tests/test_review_regressions.py` and
  `tests/test_review_regressions_anthropic.py` -- 27 tests pinning every fix
  above, 20 of which fail against the pre-fix code (the rest guard against
  over-correcting: default `compact` still works, plain functions still record
  all positional args, a successful stream still records its chunks,
  similarity bounding preserves ranking order). Each docstring states the
  observable user-facing failure rather than the implementation. Every one of
  these bugs lived in a path with no existing coverage.

- Docs: **README restructured** -- it had grown to 747 lines mixing
  onboarding content with exhaustive reference material (full API tables,
  per-provider SDK internals, tested-version ranges, design/concurrency
  notes), making it hard to scan. Split into a tight, use-case-driven
  README (289 lines: badges, quickstart, a provider table, a new "Use
  cases" section organized around why you'd reach for rewind --
  CI regression testing, reproducing a bug offline, time-travel debugging,
  diffing two runs, cost tracking -- CLI cheatsheet, and a "Learn more"
  section) plus four new reference docs carrying everything else verbatim:
  `docs/api-reference.md` (every export), `docs/providers.md` (per-provider
  coverage detail, the `base_url` trap, compatibility/tested SDK versions),
  `docs/known-limitations.md` (the honest-edges list), `docs/internals.md`
  (trace format, determinism, concurrency, matching internals). The
  README's old "Status" section (a duplicate, versioned feature list) is
  gone -- CHANGELOG.md is the single source of truth for release history.
  Every internal cross-link (anchors included) verified programmatically,
  not by eye.

## 0.7.0 (2026-07-11)

- Feature: **real multi-step agent e2e coverage for every native provider
  that has one** -- Groq, Fireworks, Mistral, Cohere, Gemini. Previously
  each was only proven at the direct-SDK-call level (real SDK over
  `httpx.MockTransport`, no framework); the committed `tests/e2e/` battery
  (real LangGraph/pydantic-ai agents, tool-calling, record->replay,
  poison-on-replay) covered OpenAI/Anthropic/litellm/MCP only. Grew it from
  13 to 18 scenarios: `scen_groq`/`scen_fireworks` use real LangGraph +
  `langchain_groq.ChatGroq`/`langchain_fireworks.ChatFireworks` (both
  confirmed, by reading their source, to construct the real `groq`/
  `fireworks` SDK clients); `scen_mistral`/`scen_cohere`/`scen_gemini` use
  pydantic-ai instead of a LangChain integration, because
  `langchain_mistralai.ChatMistralAI` does NOT use the `mistralai` package
  at all -- it hand-rolls its own `httpx` calls -- so it could never
  exercise `patch_mistral()`; pydantic-ai's `MistralProvider`/
  `CohereProvider`/`GoogleProvider` do construct the real `mistralai.
  Mistral`/`cohere.AsyncClientV2`/`google.genai.Client` clients. Together AI
  is deliberately NOT added: `langchain_together.ChatTogether` builds a
  plain `openai.OpenAI(base_url=...)` (see the entry below) and is already
  exercised by the existing OpenAI e2e scenarios.
  `mockllm.ScriptedServer` (the shared harness) gained `/v2/chat` (Cohere)
  and `*:generateContent` (Gemini) queues + body builders; Groq, Fireworks,
  and Mistral all reuse the EXISTING `/chat/completions` queue and
  `chat_message`/`chat_tool_call` builders unchanged -- confirmed by
  probing each real SDK's request path and response envelope shape, not
  assumed, that all three are openai-shaped enough to share it.
  Found via actually running the Gemini scenario (not by inspection): the
  google-genai model backend on pydantic-ai fabricates its own
  `pyd_ai_<32-hex>` correlation id per tool call client-side (Gemini's own
  function_call/function_response protocol has no id field of its own to
  echo back) and re-embeds it in the next turn's history -- a fresh,
  volatile value every run, diverging strict replay exactly like the
  timestamp in the existing `scen_volatile` scenario, and fixed the same
  way with `normalize=`. Cohere/Mistral don't need this: their tool-call ids
  come from the (scripted) server response and just get echoed back.
- Fix: **`agent-rewind[groq,e2e]` was uninstallable** -- found while wiring
  up the new e2e scenarios: `langchain-groq` (even at its latest, 1.1.3)
  requires `groq<1.0.0,>=0.30.0`, which has no overlap with the `groq>=1.0`
  floor set earlier this round, so pip's resolver failed
  (`ResolutionImpossible`) whenever both extras were requested together.
  Lowered the floor to `groq>=0.37` after running the full test suite
  against groq==0.37.1 (the top of langchain-groq's compatible range) and
  confirming it passes clean -- the same architecture (`Groq` client,
  `Completions` naming, `construct_type`, `"raw"` header) already exists
  there, so nothing is lost by lowering it.
- Feature: **three more native providers -- Groq, Together AI, and
  Fireworks** -- each a thin instantiation of the same `_Surface` machinery
  used for Mistral/Cohere/Gemini, since all three are Stainless-generated
  clones of openai's own SDK architecture. `patch_groq()` covers
  `chat.completions.create` (incl. `stream=True`/`with_raw_response`) and
  `embeddings.create`. `patch_together()` covers the same shape, adjusted
  for Together's own codegen: resource classes are suffixed `Resource`
  (`CompletionsResource`, not `Completions`) and its embedding response type
  is `Embedding`, not `CreateEmbeddingResponse`. `patch_fireworks()` covers
  chat only -- Fireworks ships no embeddings resource module at all -- and
  has its own naming trap, confirmed by reproducing a live call and
  inspecting `cast_to`: the top-level
  `fireworks.types.CompletionCreateResponse` is the *legacy*
  `/v1/completions` type (`Choice.text`, no `message`); the real chat
  completion type of the same short name lives under `fireworks.types.chat`.
  A new `_construct_stainless(module_name, ...)` helper generalizes the
  existing openai-specific lenient-construct-type revival to any Stainless
  module by name. All three construct clients *after* patching in tests
  (Groq/Together's `with_raw_response` wrappers capture the target method at
  client-construction time, same rule as Cohere). New extras: `[groq]`,
  `[together]`, `[fireworks]`; all three joined `auto_patch()` and the
  weekly sdk-canary run. All three floors verified by installing the
  candidate version and running the real test suite against it, not
  guessed: `groq>=0.37` -- lowered from an initial, less-carefully-chosen
  `>=1.0` after wiring up the e2e battery revealed `langchain-groq` (even at
  its latest, 1.1.3) caps its own `groq` dependency at `<1.0.0`, which made
  `agent-rewind[groq,e2e]` uninstallable; ran the full test suite against
  groq==0.37.1 (the top of langchain-groq's range) and confirmed clean --
  the `Groq` client, `Completions` naming, `construct_type`, and the
  `"raw"` header convention all already exist there. `together>=2.0`
  (corrected from an initial, unverified `>=1.0`) -- 1.5.35 (the last 1.x,
  which prints its own "SDK 2.0 is now available" migration banner) is the
  pre-rewrite architecture (`ChatCompletions`, no `together._models` module
  at all) and fails loudly via `PatchGapWarning`, not silently; 2.0.0 is the
  `CompletionsResource`/`construct_type` rewrite this integration targets
  and passes clean. `fireworks-ai>=1.2.0` -- versions before 1.0 (up to
  0.19.20) are an entirely different build/control-plane SDK with no
  `Fireworks` inference client at all, confirmed by installing 0.19.20 and
  inspecting it directly; 1.2.0 is both the floor and the latest release of
  the new architecture.
- Fix: **raw-response detection missed a whole newer-codegen convention**
  -- found while adding Groq's `with_raw_response` test: Groq's Stainless
  codegen stamps the `X-Stainless-Raw-Response` header value `"raw"`, not
  `"true"` the way openai's own SDK (and the original `_is_raw_request()`
  check) expects. Confirmed the same for Together and Fireworks -- all
  three use `"raw"` consistently. Fixed once in the shared helper
  (`_RAW_RESPONSE_VALUES = frozenset({"true", "raw"})`), covering all
  current and future Stainless SDKs using either convention, rather than
  patching each provider separately.
- Docs: **xAI recording designed, not built** (`docs/xai-design.md`) --
  `xai-sdk` is gRPC/protobuf and stateful, a real mechanism gap rather than
  a new `_Surface` instantiation. Confirmed by reading the installed SDK:
  the wire-level choke point (`chat_pb2_grpc.ChatStub`'s RPC methods) is
  bound per-instance with no shared seam, but one layer up,
  `xai_sdk.sync.chat.Chat.sample`/`.stream` (and the `xai_sdk.aio`
  equivalents) ARE ordinary class-level methods and are the right patch
  point -- except they take no arguments at all; the request is
  `self._proto`, mutated across prior `chat.append()` calls, so
  fingerprinting needs a new `request_from_self`-style hook rather than the
  existing args/kwargs-based one. Responses wrap raw protobuf messages, not
  pydantic/dataclasses, needing a new branch in
  `to_jsonable`/`from_jsonable`. README's "trap" callout updated: Groq,
  Together AI, and Fireworks moved out of the trap bucket (natively covered
  above); xAI is the one still in it.
- Docs: **corrected an overclaim about `patch_together()` and LangChain** --
  installed `langchain-groq`/`langchain-together`/`langchain-fireworks` and
  read what client each actually constructs, rather than assuming all three
  dedicated-package integrations are the same shape. `langchain_groq.
  ChatGroq` and `langchain_fireworks.ChatFireworks` do construct the real
  `groq`/`fireworks` SDK clients (confirmed: `patch_groq()`/
  `patch_fireworks()` apply). `langchain_together.ChatTogether` does NOT --
  it builds a plain `openai.OpenAI(base_url=<together's endpoint>)` and
  never imports the `together` package at all, so LangChain-on-Together was
  already covered by `patch_openai()` before this round shipped, and
  `patch_together()` only matters for code calling the `together` SDK
  directly. README's trap callout corrected accordingly.
- Fix: **CI never installed a single provider SDK** -- `pip install -e
  ".[dev]"` pulls in neither `httpx` nor any of openai/anthropic/litellm/
  mcp/mistralai/cohere/google-genai, so the "required" `test` status checks
  that gate every merge were passing by silently SKIPPING all 56 real-SDK
  and e2e-framework tests (confirmed by reproducing CI's exact install in a
  clean venv). Added a new `provider-integration` CI job (pinned to one
  Python version, installing every provider extra plus a new `e2e` extra for
  the framework battery) and made it a required branch-protection check
  alongside `lint`/`test`; dry-run proved 406 passed / 0 skipped before it
  was wired in. `sdk-canary` now also upgrades the e2e battery's frameworks
  (langgraph, langchain-openai, openai-agents, pydantic-ai), not just the
  provider SDKs, so it actually exercises all 13 e2e scenarios against
  latest releases. New `pyproject.toml` extras: `litellm` (previously
  undeclared despite `patch_litellm()` being core) and `e2e`.
- Feature: **tool-calling and structured output verified for Mistral, Cohere,
  and Gemini** -- these flow through the same `chat`/`generate_content`
  surfaces already patched (no dedicated code, by design), but that had never
  been exercised, only assumed. Added a MockTransport test per provider
  proving `tools=`/`response_format=`/`response_schema=` round-trip through
  record/replay with typed `tool_calls`/`function_call` intact.
- Docs: corrected the "already works via `patch_openai()` + `base_url`"
  claim -- it was true only conditionally and the original list didn't say
  so clearly enough. `AzureOpenAI` is now verified end-to-end (a real
  MockTransport round-trip over its distinct `azure_endpoint`/`api_version`
  wire path, pinned by a new regression test); DeepSeek/OpenRouter/Ollama's
  `/v1`/vLLM are the safe cases (no competing first-party SDK). **xAI** is
  flagged as a trap: it ships its own dedicated `xai-sdk` package with a
  wholly separate client hierarchy that `patch_openai()` never touches,
  confirmed by inspection to be gRPC/protobuf-based rather than httpx
  (`xai_sdk.Client` isn't an `OpenAI` subclass) -- designed but deferred,
  see `docs/xai-design.md`. Groq, Together AI, and Fireworks are the same
  shape (their own dedicated package, `patch_openai()` doesn't reach them)
  but now have native `_Surface` coverage of their own, above.
  Also documented that `patch_cohere()`'s README/CHANGELOG description had
  drifted: it never mentioned the legacy v1 `Client`/`AsyncClient`
  `embed`/`rerank` coverage added earlier this round.
- Fix: `patch_litellm()` now canary-checks `litellm.EmbeddingResponse` at
  patch time (`_check_type_canary`), matching every other provider -- the
  embedding surfaces added below had a `gap=` guard but no canary, so a
  future SDK rename would have degraded silently until first replay instead
  of warning at patch time.
- Feature: **Cohere's legacy v1 `Client`/`AsyncClient` `embed` and `rerank`
  are now recorded too** -- genuinely separate methods from `ClientV2`'s
  (confirmed: neither inherited nor shared), and still the integration path
  for older agent code (e.g. LangChain's `CohereEmbeddings` historically
  wraps v1's `Client.embed`). v1's embed response shape depends on whether
  `embedding_types` was passed (unlike v2, where it's required and the shape
  is fixed): revival discriminates between `EmbeddingsFloatsEmbedResponse`
  and `EmbeddingsByTypeEmbedResponse` via the SDK's own `response_type`
  field, through `construct_type`'s Union handling -- no request-shape
  inspection needed. v1 `chat`/`chat_stream` remain uncovered (deprecated
  endpoint, out of scope for this embeddings-focused pass).
- Fix: **real cross-version testing for the three new native providers.**
  Previously mistralai/cohere/google-genai existed in only ONE installed
  environment, so "both installed SDK sets" wasn't actually proven the way
  it is for openai/litellm. Installed genuinely older versions and ran the
  full provider test suites against them, which surfaced real drift:
  cohere's `ClientV2` doesn't exist before ~5.7, and cohere 5.9-5.13 has a
  self-inconsistent `model_dump()`/`construct_type()` round-trip for the
  embed response's nested `embeddings` field (an upstream SDK bug); mistralai
  1.5 (pre-2.0 flat layout) round-trips cleanly, proving the layout-fallback
  resolver for real rather than by inspection; google-genai's mock-transport
  injection (`HttpOptions(httpx_client=...)`) doesn't exist before ~1.50. The
  `mistralai`/`cohere`/`gemini` extras' version floors in `pyproject.toml` now
  reflect what was actually verified, not a guess.
- Feature: **embeddings are recorded** — previously the retrieval half of a
  RAG agent silently embedded LIVE during replay. `patch_openai()` covers
  `embeddings.create` (sync + async + `with_raw_response`; class-level, so
  Azure OpenAI and every OpenAI-compatible embeddings endpoint come free;
  the SDK's internal base64 encoding never leaks into replay identity — the
  trace holds the parsed float vectors), and `patch_litellm()` covers
  `litellm.embedding`/`aembedding`. Embedding usage (input-only) is counted
  by accounting, and the common OpenAI embedding models are priced
  (input-only) in the built-in table; unknown embed models stay loudly
  unpriced. Errors replay catchable as the original provider class, same as
  every other non-streaming surface, and provider-specific kwargs (e.g.
  `dimensions=`) flow into replay identity like any other -- no special
  casing needed. Batch/job-based embedding APIs (OpenAI's Batch API,
  Cohere's `embed_jobs`) are a different, upload-then-poll architecture and
  are out of scope for the `_Surface` mechanism (documented in the README).
- Feature: **three new native providers**, each a set of `_Surface`
  descriptors + a lenient revive helper + patch-time canaries:
  `patch_mistral()` (mistralai ≥1: `chat.complete`/`chat.stream` +
  `embeddings.create`, sync + the Speakeasy `*_async` twins; both the 2.x
  `mistralai.client.*` and 1.x flat layouts resolve),
  `patch_cohere()` (cohere ≥5 v2 API: `chat`, `chat_stream`, `embed`,
  `rerank`; revival via the SDK's own lenient Fern `construct_type`; the
  SDK re-binds chat methods as instance attributes at construction, so
  rewind also patches the V2 `__init__`s — construct clients AFTER
  patching), and `patch_gemini()` (google-genai, the unified SDK:
  `generate_content`, `generate_content_stream`, `embed_content`, sync +
  `client.aio`; google-genai's `usage_metadata` token schema is now counted
  by accounting, and the gemini-2.x families are priced). All three are in
  `auto_patch()`, have optional extras (`[mistral]`, `[cohere]`,
  `[gemini]`), and joined the weekly sdk-canary run.
- Feature: `_Surface.stream_method` — inherently-streaming SDK methods
  (mistral `chat.stream`, cohere `chat_stream`, gemini
  `generate_content_stream`) take the stream branch without a `stream=True`
  kwarg, and a dedicated async-generator wrapper preserves cohere's
  `async for e in client.chat_stream(...)` no-await calling convention.
- Docs: which OpenAI-compatible endpoints already work through
  `patch_openai()` + `base_url` with no extra code -- verified end-to-end for
  `AzureOpenAI` (a real MockTransport round-trip against its distinct
  azure_endpoint/api_version request path; `AzureOpenAI` turns out to
  inherit `.chat`/`.embeddings` from `OpenAI` unmodified, only overriding
  `__init__`). DeepSeek, OpenRouter, Ollama's `/v1`, and vLLM apply by the
  same class-level mechanism. Explicitly flagged as NOT covered by this: the
  coverage only applies if the agent code specifically constructs an
  `openai.OpenAI`/`AsyncOpenAI` client -- Groq, Together AI, and Fireworks
  each also ship a dedicated first-party Python package with its own client
  classes that `patch_openai()` never touches (given native `_Surface`
  coverage of their own later this round); xAI's is the one left uncovered.
  AWS Bedrock recording is
  designed but deferred (`docs/bedrock-design.md`): boto3 builds client
  methods per instance, so it needs a `botocore` `_make_api_call` hook, not
  a `_Surface`.

Scale: the trace-size ceiling was payload bytes (multimodal content re-sent
every turn), not step count. Three additions, all optional and
backward-compatible — plain recordings stay format v1:

- Feature: **blob externalization** — `record(path, externalize=N)` stores
  payload leaves ≥ N bytes as content-addressed files under
  `<path>.blobs/<sha256>` with a marker in the event line. A repeated image
  is stored ONCE: 200 turns re-sending a 1 MB image record as a 72 KB trace
  plus one blob (vs ~200 MB inline; measured in tests/test_scale.py). Replay
  identity is unchanged (fingerprints are computed over the full content,
  before externalization and after redaction — the redactor always sees the
  real payload). `fork(save_as=…)` copies the referenced blobs so fork traces
  stay self-contained; `Trace.dump` does the same. Marks the trace format
  **v2**; older rewinds reject it loudly instead of serving marker dicts, and
  a missing blob raises a TraceFormatError naming the sha and expected path —
  never a silent None. The user-sentinel escape ladder covers the new marker
  (a user dict shaped like `{"__rewind_blob__": …}` round-trips verbatim).
- Feature: **lazy trace loading** — `Trace.open(path)` scans once into a
  ~200-byte-per-event skeleton (`EventMeta`) and hydrates full events on
  access (stateless per-line reads + a small LRU, thread-safe). `replay()`,
  `fork()`, and the CLI now open traces this way, so replay memory is
  O(events) rather than O(bytes) — including for old v1 traces with inline
  payloads. `ParallelMatcher` scans the skeletons, keeping identity matching
  O(N) total hydrations instead of O(N²) (pinned by an instrumented test);
  `trace.events` on a lazy trace is a full Sequence (`LazyEventList`), so
  custom matchers and the TUI work unchanged. `Trace.load` keeps the eager
  semantics.
- Feature: **`rewind compact <trace>`** gzips a finished trace for archival
  (repeated-history JSONL typically shrinks 10–50×); `Trace.load/open` sniff
  the gzip magic and read `.rewind.gz` transparently (eagerly — no random
  access into gzip). Live recording stays uncompressed: per-line flush is the
  crash-safety guarantee. A compacted `run.rewind.gz` keeps resolving blobs
  from `run.rewind.blobs/`.
- Rejected (recorded so it isn't relitigated blind): **delta-encoding
  requests** against the previous turn. It would break the format's stated
  core properties — human-inspectable, git-diffable, torn-line tolerant (one
  corrupt middle line would poison reconstruction of every later request) —
  and blobs + compaction deliver the practical win without the semantic risk.

## 0.5.0 (unreleased)

- Feature: **patch-time SDK self-checks** (`PatchGapWarning`, exported).
  rewind hooks SDK internals that can move in any point release; previously a
  moved layout was discovered mid-run (call-site warnings) or not until
  replay. `patch_*()` now warns at patch time, once per gap, when a namespace
  imported fine but an expected class/method is missing (e.g. the
  `ResponsesWithStreamingResponse` seam the Agents SDK's streaming rides), and
  a revival canary warns if the SDK's `construct_type` is gone (replay would
  degrade to dicts). Old SDKs that legitimately predate a namespace stay
  silent. A new README **Compatibility** section states the tested SDK ranges
  and exactly how each miss degrades, and a weekly `sdk-canary` CI workflow
  runs the suite against the *latest* openai/anthropic/litellm/mcp releases
  to catch upstream movement before users do.
- Fix: replayed provider errors now carry a synthetic **`e.response` shim**
  exposing `status_code`, `headers`, and the error body via `.text`/`.json()`
  — recorded from the live response's scalars (redactor-visible) — so
  retry-after backoff recovery that reads `e.response.headers` reproduces
  offline. Attributes that were never recordable (`e.response.request`, live
  connections) raise an AttributeError naming rewind instead of a mystery.
  Documented precisely in Known limitations.
- Simplified: the `_streaming_shim_active` contextvar is gone — the
  with_streaming_response shim now signals its inner patched call through the
  same `_provider_depth` re-entrancy mechanism every other nested provider
  call uses. One concept, one mechanism; behavior unchanged.
- Tests: the real-framework end-to-end battery is now **committed** at
  `tests/e2e/` (13 scenario scripts + a parametrized runner that skips per
  missing framework), instead of living outside the repo. New coverage for
  the previously untested release claims: multimodal payloads (base64
  image parts through real openai chat + Responses, byte-exact image-bytes
  tool results), LangGraph **parallel fan-out** replayed with
  `match="parallel"`, cross-process record → replay → `fork`-resume →
  replay (fresh interpreters, varied `PYTHONHASHSEED`; plus a real
  Agents-SDK cross-process variant), genuine multi-thread recording through
  a patched provider + `patch_thread_pool()` with identity-based replay,
  CLI price-override/diff-exit-code/stepper-fallback paths, and a scale
  characterization test (5k events / ~22 MB: load ~0.1 s, strict replay
  ~0.25 s) pinning the documented in-memory ceiling.
- Docs: Known limitations now state the whole-trace-in-RAM design and its
  real ceiling (payload bytes, not step count) with mitigation guidance;
  indexed/lazy loading + opt-in gzip added to the roadmap.
- Refactor: the eight near-identical provider wrapper bodies in
  `integrations.py` (sync/async × create/parse × chat / Responses / anthropic /
  anthropic-beta, plus litellm) are now ONE shared wrapper ladder driven by
  per-surface `_Surface` descriptors. Behavior, event names, and recorded
  shapes are unchanged (the full suite passes without test edits); adding a
  provider surface is now a descriptor plus an installer line, and a fix to
  the ladder lands on every surface at once.
- Fix (found by the refactor's contract test): a **nested provider stream**
  was recorded twice. `intercept()` guards nested provider calls (litellm
  driving the openai SDK records once), but `stream_intercept` had no such
  guard, so `stream=True` through a wrapping provider recorded the same
  logical stream as two events — desyncing positional replay. The stream
  record path now sets the same re-entrancy depth around its live open, and
  `stream_intercept` passes nested provider streams through.
- Fix: **mid-stream** replayed errors are now catchable as the original
  provider class too. The error-recovery fix below covered errors served from
  `Event.error`, but an error raised DURING stream iteration was re-raised as a
  plain `ReplayedError` with `step=-1` — an agent that catches a provider error
  around its stream loop and retries recorded fine and then crashed on replay.
  `ReplayStream`/`AsyncReplayStream` now raise via `make_replayed_error` and
  carry the real step (`Session.handle_stream` tags the served payload with the
  event seq). The anthropic `messages.stream()` helper additionally DROPPED
  mid-stream errors entirely (recorded as a plain truncation, replay silently
  ended the stream); its recording tap now finalizes with the error, and
  replayed streams re-raise it after the consumed events — from iteration,
  `text_stream`, and `get_final_message()` alike.
- Fix: `rewind stats` / `account()` now find the usage and model recorded in
  **OpenAI Responses API streams** (the Agents SDK path), where they ride on
  the terminal `response.completed` event under `chunk["response"]` rather
  than top-level. Such traces previously reported "no recorded usage" even
  though the usage was demonstrably in the file.
- Fix: the built-in price table no longer silently misbills newer model
  families via longest-prefix fallback: `gpt-4.1` matched the original `gpt-4`
  key ($30/$60 vs $2/$8 — a 15x overestimate with `priced=True`), `o1-pro`
  matched `o1` (a 10x underestimate). `price_for` now refuses to let a
  digit-final key capture a dotted version bump (dated snapshots like
  `gpt-4-0613` / `gpt-4o-2024-08-06` still match), and the table adds the
  gpt-4.1/gpt-4.5/gpt-5, o1-pro/o3/o3-pro/o4-mini, and claude-opus-4/-4-1 /
  claude-sonnet-4 families. Unknown stays loudly `unpriced`, never guessed.
- Fix: `replay(..., require_full_consumption=True)` now counts events actually
  **served** rather than cursor progress, so a fuzzy match that skipped past
  recorded events fails the gate instead of silently satisfying it ("the whole
  trace replayed" now means every event was delivered). The
  `UnconsumedEventsWarning` message reports the served count the same way.
- Changed: the session lock now covers only the stateful core (match decision,
  seq reservation, event append). Request canonicalization — including the
  user's `redact=` callable — runs before it, and replay delivery (`on_step`,
  a `break_at` debugger pause, raising a replayed error) runs after it, so a
  slow redactor no longer serializes concurrent recording and sitting at a
  breakpoint no longer freezes other threads' replayed calls. (In
  multi-threaded replays, `on_step` callbacks may now interleave across
  threads; single-threaded behavior is unchanged.)
- Feature: `ReviveFallbackWarning` (exported) fires — once per payload type —
  when replay cannot revive a recorded payload into its SDK type and serves
  the raw dict instead (SDK missing at replay time, or its private internals
  moved). Previously this degraded silently and surfaced as a mystery
  `'dict' object has no attribute ...` inside the framework.
- Feature: the pytest marker forwards `normalize=` and `redact=` —
  `@pytest.mark.rewind_trace("golden.rewind", normalize=drop_volatile)` — so
  golden-trace tests of volatile-prompt agents work under strict matching and
  recorded goldens can be scrubbed, matching the context-manager API.
- Fix: a dict **key** that degrades to its repr now emits
  `LossySerializationWarning` at record time like a value would (the "you
  learn about fidelity loss while you can still fix it" promise covers both).
- Fix: patch bookkeeping (`_install_patch` refcounts) is now thread-safe;
  concurrent `patch_*()` calls from two threads could previously double-wrap a
  target and leak interception past the last `unpatch()`.
- Fix: `fork()` with a custom matcher that declares `positional = False` but
  lacks `serve_prefix()` now raises a `TypeError` spelling out the contract at
  entry, instead of an opaque mid-run `AssertionError`.
- CI/typing: `mypy --strict` is green again and runs in CI alongside ruff and
  pytest (two latent errors fixed: the synthetic replayed-error class
  construction in `errors.py`, and a context-manager `__exit__` annotation in
  `integrations.py`).
- Feature: `normalize=` hook on `record()`/`replay()`/`fork()` canonicalizes a
  request's replay **identity** before it is fingerprinted, so an agent that
  stamps volatile data into prompts (a timestamp, uuid, per-run id, or a
  framework field like the Agents SDK's random `prompt_cache_key`) still replays
  under the default `strict` matcher. Pass the SAME function at record and
  replay; it drops the volatile field from the fingerprint while the stored
  request keeps its real value. Distinct from `redact=` (cosmetic, record-only,
  never touches the fingerprint). Verified end-to-end: a timestamped-prompt agent
  diverges under strict without it and replays fully offline with it.
- Feature: `patch_thread_pool()` copies the submitting thread's contextvars
  context into stdlib `concurrent.futures.ThreadPoolExecutor` workers, so
  decorated/patched calls made in `executor.submit(...)`/`map(...)` are recorded
  and replayed (previously they ran session-less and only emitted a
  `ThreadlessCallWarning`). Replay such runs with `match="parallel"` (worker
  order is nondeterministic). Only needed for RAW stdlib thread pools — asyncio
  tasks and context-copying frameworks (LangChain's own `ContextThreadPoolExecutor`,
  verified) already record fine without it.
- Feature: `patch_openai()` now records **OpenAI Agents SDK streaming**
  (`Runner.run_streamed`). The SDK streams via
  `client.responses.with_streaming_response.create(stream=True)` — the raw-SSE
  path — which rewind previously passed through unrecorded (a streamed agent run
  recorded ZERO events and went live on replay). rewind now wraps
  `ResponsesWithStreamingResponse`/`AsyncResponsesWithStreamingResponse` and taps
  the stream at the `api_response.parse()` boundary the SDK consumes, reusing the
  ordinary streaming record/replay machinery. Records under
  `openai.responses.create` (same fingerprint as `create(stream=True)`), so a run
  records and replays fully offline. Verified end-to-end against the real
  unmodified `Agent`/`Runner`. `ReplayStream`/`AsyncReplayStream` are now proper
  self-iterators (`__next__`/`__anext__`), since the SDK's stream wrapper calls
  `__anext__` on the object directly rather than via `__aiter__`.
- Fix: recorded errors now replay as an exception **catchable as the original
  provider class**, not only as `ReplayedError`. An agent that recovers from a
  transient error — `try: create(...) except openai.RateLimitError: retry()` —
  previously diverged on replay: rewind raised `ReplayedError`, the `except`
  clause missed it, and the run crashed instead of recovering. Now the error
  record also stores the class `module`/`qualname` and commonly-inspected scalar
  attributes (`status_code`, `code`, `param`, `request_id`, `retry_after`,
  `body`); on replay rewind resolves the class and raises an instance that
  subclasses **both** it and `ReplayedError`, with those attributes
  reconstructed and the original `__init__` bypassed (it may need a live HTTP
  response). So `except ProviderError` catches it and the recorded recovery
  reproduces offline — verified through LangChain (openai `InternalServerError`)
  and pydantic-ai + Claude (anthropic `OverloadedError`, which pydantic-ai now
  re-wraps into `ModelHTTPError` on replay exactly as at record). Falls back to a
  plain `ReplayedError` when the class can't be resolved (old traces, or a
  renamed/uninstalled class), so `except ReplayedError` keeps working.
- Fix: `patch_anthropic()` now also intercepts the **beta Messages namespace**
  (`client.beta.messages.create`, sync + async, streaming and not, plus the
  `with_raw_response` wrapper). pydantic-ai and other frameworks call
  `beta.messages.create` BY DEFAULT, not `messages.create` — it reaches the
  network on a separate path, so before this a real Claude agent recorded ZERO
  events and every call went live on replay (offline replay was impossible).
  Recorded under `anthropic.beta.messages.create`; revives the `BetaMessage` via
  the SDK's lenient `construct_type` and records with `exclude_unset`. Found by
  driving a real pydantic-ai + Claude agent offline. Anthropic revival in
  general now goes through `construct_type` too (same cross-version robustness as
  the openai fix below).
- Fix: openai record/replay is now robust across SDK versions. rewind revived
  recorded openai JSON with strict `model_validate`, but the SDK builds its own
  objects from HTTP bodies *leniently* (`construct_type`). openai 2.45 typed
  `usage.input_tokens_details.cache_write_tokens` as a *required* int the API can
  omit, so the live object held `None`, rewind recorded `None`, and strict
  revival then rejected it — revival raised, rewind degraded to the raw dict, and
  real frameworks crashed on `response.usage`. All openai revival now goes
  through the SDK's own `construct_type` (falling back to `model_validate`, then
  the raw dict), matching how the SDK parses responses. Found by driving the real
  **OpenAI Agents SDK** offline; without it every Responses-API agent replay
  crashed on openai>=2.45.
- Fix: non-streaming openai Responses calls are now recorded with `exclude_unset`
  (only the fields the API actually sent), like the streaming path already did.
  A full `model_dump()` materialized SDK-declared-but-unsent fields (e.g.
  `function_call.namespace=null`, `caller`); on replay `construct_type` marked
  those phantom fields "set", so a MULTI-TURN agent re-serialized them into the
  next request and the run diverged under the default strict matcher. With
  exclude_unset recording, a real multi-turn OpenAI Agents SDK run now records
  live and replays fully offline (zero sockets) under strict matching.
- Fix: `patch_openai()` now also intercepts the OpenAI **Responses API**
  (`client.responses.create` / `.parse` / `.stream(...)`, sync and async,
  streaming and not, including the `with_raw_response` wrapper on both
  `create` and `parse`). It reaches the network by a different path than
  `chat.completions.create`, and the OpenAI Agents SDK (>=0.18) uses it BY
  DEFAULT (`_use_responses_by_default=True`) — so an agent built on the
  Responses API previously went live during record (recording zero events) and
  hit the network again on replay, crashing offline. The `responses.stream(...)`
  helper is `partial(self.create, stream=True)` under the hood, so it is covered
  transitively by the create patch (raw events plus `get_final_response()`
  replay offline). The `responses` submodule is imported lazily inside the
  patch (it is not auto-imported by `import openai`), and revival is best-effort
  via the SDK's own `Response.model_validate` / `parse_response`, degrading to
  the recorded dict on any version mismatch — mirroring the chat-completions
  patch.
- Fix: `client.messages.with_raw_response.create(...)` on the Anthropic client
  now records and replays offline, and `with_streaming_response.create(...)` is
  passed through with a warning. The Anthropic SDK is Stainless-generated with
  the same `X-Stainless-Raw-Response` header as OpenAI, and frameworks
  (`langchain_anthropic`) call the raw wrapper then `.parse()` it — but
  `patch_anthropic` handled neither header, so it recorded the raw
  `LegacyAPIResponse`'s repr (dropping the message) and crashed replay's
  `.parse()` with `AttributeError`. The create/async-create patches now mirror
  the OpenAI create patch's raw-response handling.
- Fix: `client.chat.completions.with_raw_response.parse(...)` now records and
  replays offline. This is exactly how `langchain_openai` (and thus LangGraph's
  `create_react_agent`) does structured output in chat-completions mode:
  `raw = ...with_raw_response.parse(**payload); response = raw.parse()`. The
  `create` patch honored the raw-response marker (recording the *parsed*
  completion and serving a `RawResponseShim` on replay), but the `parse` patch
  did not — so at record time it captured only the un-serializable
  `LegacyAPIResponse`'s repr (dropping the parsed payload), and on replay it
  returned a bare dict whose `.parse()` raised `AttributeError`, crashing every
  offline replay of a structured-output agent. The `parse`/async-`parse` patches
  now mirror `create`: unwrap and record `raw.parse()`, return the genuine raw
  object live, and wrap the revived typed model in a `RawResponseShim` on replay.
- Fix: `client.chat.completions.with_streaming_response.parse(...)` (the raw-SSE
  variant, `X-Stainless-Raw-Response: stream`) is now passed straight through
  with a warning instead of recording the un-serializable streaming response's
  repr as a bogus event — the same guard `create` already had for
  `with_streaming_response.create(...)`. Surfaced while fixing the
  `with_raw_response.parse()` bug above: `parse` handled neither raw-response
  header that `create` handled.
- Fix: the pytest plugin gives each parametrization of a `rewind_trace`-marked
  test a *distinct* golden-trace filename again. The per-param suffix derived
  from `callspec.id` by replacing `/` and `\` with `_`, which is lossy —
  `dir/file` and `dir_file` both mapped to `…[dir_file].rewind`, so under
  `--rewind-record` one param silently clobbered the other's golden and it then
  diverged on replay. The id is now percent-escaped (injective), so distinct
  params never collide while ordinary ids like `us-east-1` stay readable.
- Fix: the curses TUI stepper's expanded detail pane no longer crashes on a
  foreign/hand-edited trace whose `duration_ms` is non-numeric. It formatted the
  field directly (`f"{ev.duration_ms:.1f}ms"`), which raised on a string; it now
  routes through the same `_ms` coercion the line viewer uses, matching the
  viewer's tolerance of wrong-typed display-only fields.
- Fix: a `--price` / `account(prices=…)` override keyed by a provider-prefixed
  or `@date`-tagged model name (e.g. `openai/gpt-4o`, exactly what `rewind
  stats` displays and tells you to copy) is now applied. Override keys were
  stored verbatim while lookup normalized the event model, so a prefixed key
  could never match and a stale built-in price silently won. Override keys are
  now normalized the same way the event model is.
- Docs: documented a known limitation — a redactor that RETURNS a dict whose
  sole key is one of rewind's internal byte-marker sentinels
  (`__bytes_utf8__`/`__bytes_hex__`/`__rewind_literal__`) will have it revived to
  `bytes` on replay. Redactor output is re-canonicalized without escaping (so a
  genuine bytes value the redactor keeps isn't double-escaped), which cannot
  distinguish a fresh redactor-introduced marker-shaped dict from a real marker.
- Fix: `Trace.load` → `dump` is idempotent for header `meta` again. `header()`
  re-canonicalized `meta` with escaping on every dump, so a marker-shaped or
  bytes-derived meta sub-dict gained another `__rewind_literal__` wrapper each
  save — the header drifted structurally and grew without bound across
  load/dump cycles (e.g. repeated `fork` saves). Header meta is now canonicalized
  with escaping disabled: meta is never revived (`from_jsonable` applies only to
  event responses), so escaping it was pointless there and non-idempotent.
- Fix: a `bytes` response recorded WITH a redactor set (even an identity
  redactor) is no longer corrupted. Redaction re-canonicalizes the redactor's
  output through `to_jsonable`, which runs a second time over data the first
  pass already turned into a bytes marker; `to_jsonable` is not idempotent on
  its own markers, so the second pass ESCAPED the marker (as if it were a
  colliding user dict) and the bytes replayed as a marker dict. The
  re-canonicalization pass now runs with escaping disabled (`_escape=False`) —
  the first pass already escaped genuine user collisions.
- Fix: token accounting for OpenAI-compatible streams that emit CUMULATIVE
  per-chunk usage (vLLM/SGLang `continuous_usage_stats`) now takes the LAST
  usage-bearing chunk (final totals) instead of the first, which undercounted
  output tokens and cost. Standard OpenAI streams (usage only on the trailing
  chunk) and the Anthropic split-usage path are unaffected.
- Fix: a `rewind` session opened while an outer patched-provider call is live
  (e.g. a rewind-backed cache installed as an httpx transport under a client
  that is itself being recorded) no longer inherits the outer call's provider
  depth. Session entry now resets `_provider_depth` to 0 (restored on exit), so
  the inner session intercepts its own provider calls instead of mistaking them
  for already-captured nested ones — which had made an inner replay go live
  (serving wrong data) or an inner record silently drop the event.
- Fix: a tool/LLM value that is a dict whose SOLE key equals an internal bytes
  marker (`{"__bytes_utf8__": "..."}` / `{"__bytes_hex__": "..."}`) now
  round-trips as that dict instead of being silently revived to `bytes` on
  replay. `to_jsonable` escapes such a collision (wrapping it under
  `__rewind_literal__`) and `from_jsonable` unwraps it; genuine `bytes` (which
  come from the bytes branch, not the dict branch) are untouched, so the two are
  now unambiguous. Round-trips are idempotent even for nested/self-referential
  marker shapes.
- Fix: decorating a `functools.partial` or a callable class instance (neither
  has `__name__`/`__qualname__`) no longer embeds a per-process memory address
  in the call's `Event.name` and fingerprint. The name fell back to `repr(fn)`,
  whose address differs across interpreters, so a valid record-now/replay-later
  run silently diverged; the fallback name is now address-normalized (matching
  how `to_jsonable` treats every other repr), so `rewind.tool(partial(fn, x))`
  and `rewind.llm(SomeClient())` replay across processes.
- Fix: a redactor's RETURN value is now re-canonicalized through `to_jsonable`.
  A redactor that returned a non-JSON-native value (bytes it wants to keep, a
  pydantic model, a set) had it written via json's `default=repr` — silently,
  with no `LossySerializationWarning` and no lossless marker — so strict replay
  served a bare repr string instead of the structured response. Redactor output
  now goes through the same fidelity ladder and record-time warning as any other
  recorded value.
- Fix: a stream that OPENS successfully but raises on its FIRST chunk (zero
  chunks consumed) now replays by opening the stream and raising DURING
  iteration, matching what the agent saw. It was misclassified as a create-time
  error (the finalize branch keyed on emptiness alone) and replayed at the
  `create()` call site, moving the exception and escaping an agent that guards
  only its consumption loop. Finalize now distinguishes a create-time failure
  (`at_open=True`, `create()` itself raised) from a post-open iteration failure.
- Fix: a reused `ParallelMatcher` instance no longer leaks state between
  sessions. `replay(match=ParallelMatcher())` is documented, and holding one
  instance across two replays made the second (byte-identical) run spuriously
  `DivergenceError` — its `consumed` set still held the first run's events. A
  matcher's per-session state is now cleared at session entry via an optional
  `reset()` hook (the stateless strict/ordered/fuzzy matchers already reused
  fine; the common `match="parallel"` string form was never affected because it
  mints a fresh matcher each time).
- Fix: a `set`/`frozenset` in a request no longer causes spurious cross-process
  replay divergence. `to_jsonable` now canonicalizes sets to a **sorted list**
  (mirroring tuple → list) instead of degrading them to a `{"__repr__": "{…}"}`
  marker. A set's repr order derives from element hashes, and CPython randomizes
  string/bytes hashing per process (`PYTHONHASHSEED`), so the same set fingered
  differently in each fresh interpreter — a valid record-now/replay-later run
  spuriously `DivergenceError`ed at the first offending step under
  `match="strict"`/`"parallel"`. Sets of ints happened to be stable (ints aren't
  hash-randomized); sets of strings were not. Fingerprints are now
  process-independent. The same fix covers non-string dict **keys**: a
  `frozenset` key (hash-ordered `str()`) or a custom-object key (whose `str()`
  embeds a per-process memory address) now stringifies through the same
  canonicalization (sets → sorted list, objects → address-normalized marker),
  so they no longer leak hash order / addresses into the fingerprint. And it
  covers set fields **inside a pydantic model**: `model_dump(mode="json")`
  flattens a `set`/`frozenset` field to a *hash-ordered* list before
  `to_jsonable` sees it (so the set branch never ran and the fingerprint was
  process-unstable) — the set order is now re-derived from a parallel
  `mode="python")` dump and sorted, while non-set scalar fields (`AnyUrl`,
  `datetime`, `enum`, …) keep their clean json form.
- Fix: `Trace.load` validates that `kind`/`name`/`fingerprint` are strings
  (they drive matching); a non-string one now raises `TraceFormatError` at load
  rather than crashing `render_text`/`rewind show`/`diff` with a raw `TypeError`
  downstream.
- Fix: the `rewind` CLI viewer tolerates a foreign/hand-edited trace whose
  display-only fields are the wrong type — a non-numeric `ts`, `duration_ms`, or
  header `created_at` now renders as `??`/`0.0` instead of crashing with a raw
  traceback (these fields don't affect replay, so the trace stays loadable).
- Fix: `ScriptedLLM` now raises a scripted exception CLASS (not just an
  instance) instead of silently constructing and returning it, and calls a
  scripted callable with the request as keyword args (`item(**request)`),
  matching the documented "called with the request kwargs".
- Fix: `auto_patch()`/`patch_*()` roll back already-installed patches if a
  later patcher fails unexpectedly (e.g. SDK layout drift raising a non-
  `ImportError`), and validate all provider names before installing any, so a
  partial failure can't leak patches with no returned `unpatch()`.
- Fix: `diff` rendering selects an event's outcome with `error if error is not
  None else response` (matching the identity/comparison logic), so a
  falsy-but-present error can't disagree between the diff verdict and its render.
- Fix: streamed chunks are recorded with `model_dump(exclude_unset=True)`, so a
  revived chunk keeps its sparse `model_fields_set`. Previously a full dump
  marked every field "set", so an arguments-only tool-call delta revived with
  `type=None` marked set and corrupted the SDK's stream accumulator — OpenAI's
  `client.chat.completions.stream(...)` with tool calls recorded fine but
  crashed on replay (`assert new_tool.type == "function"`). Now replays cleanly.
- Fix: `Trace.load` degrades two more corrupt inputs to `TraceFormatError`
  instead of a raw exception: a non-integer `seq` (a JSON string/null, which
  crashed the seq sort with a bare `TypeError`) and a binary / non-UTF-8 file
  (a bare `UnicodeDecodeError`).
- Fix: the pytest plugin gives each parametrization its OWN trace file
  (`golden[param].rewind`). A single shared path meant last-writer-wins under
  `--rewind-record` (an all-green record run) followed by all-but-last params
  diverging on replay.
- Fix: a `rewind_trace` test that fails on replay (e.g. `DivergenceError`) no
  longer also emits a spurious `UnconsumedEventsWarning` about the expected
  short read — pytest doesn't propagate the test's exception through the
  fixture, so the plugin now suppresses that warning when the test failed.
- Fix: provider auto-patch re-entrancy. When two providers are patched and one
  wraps the other (`litellm.completion(model="gpt-4o")` internally calling the
  OpenAI SDK), the single logical call is now recorded ONCE, not twice — no more
  doubled `account()` cost or an orphaned nested event (`UnconsumedEventsWarning`)
  on replay. Decorator nesting (a `@rewind.tool` that calls a `@rewind.llm`) is
  unaffected: those are distinct ops and still both record.
- Fix: a stream that raises AFTER yielding chunks now records the consumed
  chunks AND the error, and replay re-yields those chunks then raises at the
  same point — instead of dropping the chunks and raising immediately (which
  diverged from what the agent actually saw). A stream that fails before any
  chunk still raises at stream-open, matching the live create-time failure.
- Fix: non-finite floats (`NaN`/`Infinity`/`-Infinity`) are recorded as a repr
  marker (with a `LossySerializationWarning`) rather than a bare `NaN`/`Infinity`
  token, which is invalid JSON — strict parsers (node's `JSON.parse`) rejected
  it and `jq` silently corrupted `NaN` to `null`. The trace stays valid,
  git-diffable JSON-lines.
- Fix: a dict whose distinct keys collapse to the same JSON string key (e.g.
  `{1: "a", "1": "b"}`) now emits a `LossySerializationWarning` instead of
  silently dropping one entry.
- A decorated/patched call made in a raw thread (`threading.Thread` /
  `ThreadPoolExecutor`) — whose contextvars context has no session — now emits a
  one-time `ThreadlessCallWarning` when a session is active elsewhere in the
  process, so a silently-unrecorded call no longer leaves a mysteriously
  incomplete trace. Propagate the context (`contextvars.copy_context().run(fn)`,
  or `asyncio.to_thread`) to capture it.
- `Trace.load` warns when event seqs are non-contiguous (a gap) — the
  signature of a concurrent run that crashed mid-flight — instead of silently
  loading a trace that desyncs positional (`strict`/`ordered`) replay.
- Fix: a fork with a non-positional matcher (`match="parallel"|"fuzzy"`) mints
  live-suffix event seqs from a dedicated counter at the fork boundary, so a
  live call that fires while the prefix cursor still lags the boundary can no
  longer collide with an unconsumed prefix event (which corrupted a `save_as`
  trace with duplicate/holed seqs).
- Cost + token accounting: `rewind stats` now prints a per-model token and
  estimated-cost table (tokens are exact, summed from recorded `usage`; cost
  is a best-effort estimate from a built-in, overridable price table).
  `--price MODEL=IN/OUT`, `--prices-file PATH`, and `--no-cost` override or
  suppress pricing; usage-less calls (usage-less streams, errors) are reported
  as unknown, never silently zero. Native Anthropic prompt-cache tokens
  (`cache_read_input_tokens`/`cache_creation_input_tokens`) are summed into
  input — but only when the base came from Anthropic's `input_tokens` key;
  usage already normalized to `prompt_tokens` (OpenAI, or litellm which folds
  the cache into `prompt_tokens`) is left untouched so cache tokens are never
  double-counted. The total reads `n/a`/`…+` rather than a definitive `$0.00`
  when models are unpriced. Exposed programmatically as `rewind.account(trace)`
  → `Accounting` (with `ModelUsage`/`ModelPrice`/`DEFAULT_PRICES`).
- Full-screen TUI stepper: `rewind show --tui` (and `-i` auto-upgrades on a
  real terminal) opens a two-pane curses browser — scrollable event list plus
  request/response detail — with `j`/`k` navigation, `g`/`G`, paging, `/` to
  filter, `enter` to expand, `q` to quit. Stdlib-only; degrades gracefully to
  the line stepper when curses/TTY is unavailable (`--no-tui` forces it).
- `patch_openai()` now also covers the call paths it previously missed:
  - `chat.completions.parse(...)` (structured output, sync + async) is
    intercepted and recorded under `openai.chat.completions.parse`; replay
    rehydrates the typed `.choices[].message.parsed` via the SDK's own parser
    (best-effort, degrading to the recorded dict). Tool-less parses revive the
    typed model too — the SDK's parser is handed an empty tool list rather than
    `None`, which newer openai rejects.
  - the `chat.completions.stream(...)` context-manager helper now records and
    replays offline: the stream stand-ins expose the `.response` the SDK's
    `ChatCompletionStream` reads, so iteration, `get_final_completion()`, and
    early-abort all work (sync + async).
  - `with_streaming_response.create(...)` (raw SSE) can't be recorded
    faithfully, so it now emits a one-time `LossySerializationWarning` and
    passes through to the live API instead of recording a broken repr.
  All paths are guarded by attribute existence, so `patch_openai()` is still a
  clean no-op on SDKs that predate `parse`/`stream`.
- `patch_mcp()`: record/replay Model Context Protocol tool-server calls on
  `mcp.ClientSession` — `call_tool` (a `tool` event), `list_tools` (`tool`),
  and `read_resource` (`memory`). A `CallToolResult(isError=True)` is recorded
  as a normal response and revived on replay (not mapped to an error, so it
  never raises on replay); a raised `McpError` records and replays as a
  `ReplayedError`. Positional and keyword calls fingerprint identically;
  runtime-only kwargs (`read_timeout_seconds`, `progress_callback`) are
  forwarded but not recorded. Registered in `auto_patch()`/`patched("mcp")`,
  refcounted. New optional extra `agent-rewind[mcp]`.
- `patch_anthropic()`: auto-patch the Anthropic Messages API — `Messages.create`
  / `AsyncMessages.create` (non-stream and `stream=True`) plus the
  `messages.stream(...)` context-manager helper (sync + async). Recorded under
  `anthropic.messages.create` / `anthropic.messages.stream`; replay revives
  `anthropic.types.Message` and the raw `Raw*StreamEvent` chunks (best-effort,
  degrading to the recorded dict). `messages.stream()` captures
  `get_final_message()` via a terminal marker, so `text_stream` and the final
  message both replay offline; an aborted stream replays its partial text and
  raises a clear error on `get_final_message()`. Registered in `auto_patch()`
  and `patched("anthropic")`, refcounted like the other patchers.
- Concurrency: synchronous recorded calls no longer hold the session lock
  across the live call. A slow `@rewind.tool` bridged onto an event loop
  (`asyncio.to_thread`) no longer stalls the loop or serializes other
  recorded calls; the lock is held only to reserve the call-start seq and to
  append the finished event (matching the async path). Ordering is unchanged
  (seqs are call-start; `Trace.load` re-sorts by seq).

## 0.4.0 (unreleased)

- Configurable matchers: `replay(..., match=FuzzyMatcher(threshold=0.8,
  window=16))` — `match=` accepts a `Matcher` instance alongside the
  strategy names, and `Matcher`/`StrictMatcher`/`OrderedMatcher`/
  `FuzzyMatcher`/`ParallelMatcher` are exported from `rewind`.
- CLI: missing/corrupt trace files (and directories) print a one-line
  `rewind: error: ...` and exit 2 instead of dumping a traceback;
  `rewind show` aligns the name column for `memory` events.
- Typing: `mypy --strict` clean; the wheel ships `py.typed`.
- Fix: replay identity (fingerprint) is now computed over the un-redacted
  request, so a `redact=` that scrubs request payloads no longer makes the
  trace fail strict/parallel replay. The redactor also sees recorded error
  dicts, so secrets in exception messages can be scrubbed.
- Fix: stable fingerprints for non-JSON-able arguments — memory addresses
  in the `repr` fallback (`<Agent object at 0x…>`) are stripped, so
  replaying an unchanged program from a fresh process no longer diverges
  (e.g. `@rewind.tool` on an instance method).
- Fix: `to_jsonable` breaks self-referential structures with a `__cycle__`
  marker instead of raising `RecursionError` and killing the live run.
- Fix: pydantic models are recorded via `model_dump(mode="json")`, so a field
  that is a pydantic-native non-JSON type (an `AnyUrl`, `datetime`, `enum`)
  serializes to its JSON primitive and round-trips on replay instead of
  degrading to a lossy `repr`. This is what let an mcp `read_resource` result
  (`contents[].uri` is an `AnyUrl`) revive back into a real `ReadResourceResult`
  rather than a raw dict.
- Fix: a cancelled async call (`asyncio.CancelledError`) records its
  reserved seq instead of leaving a hole that desynced positional replay.
- Fix: `record(meta=...)` no longer crashes on a non-JSON-able meta value
  (degrades to `repr`, matching event serialization).
- Fix: `require_full_consumption=True` no longer masks an in-flight
  exception (e.g. `DivergenceError`) with its `AssertionError` from the
  `finally` block.
- Fix: `Trace.load` raises `TraceFormatError` (not a raw `AttributeError`/
  `TypeError`) on a valid-JSON-but-not-an-object event line or a
  non-integer format version.
- Fix: `replay(break_at=K)` validates `K` against the trace length instead
  of silently never firing.
- Fix: under `match="ordered"`/`"fuzzy"`, replaying a `stream=True` call
  against a non-streaming recording now raises a clear `DivergenceError`
  explaining the stream/non-stream drift, instead of a bare `KeyError`.
- Fix: `record(meta=...)` tolerates non-string dict keys (routed through
  the same fidelity ladder as events).
- Fix: the `repr` address-stripping is anchored to CPython's `" at 0x…>"`
  form, so a custom `__repr__` carrying meaningful hex is not collapsed.
- Fix: `Trace.load` raises `TraceFormatError` on a scalar (non-object)
  header line instead of a raw `TypeError`.
- Fix: passing a matcher *class* (`match=StrictMatcher`) instead of an
  instance raises a clear `TypeError` up front.
- pytest plugin: a `rewind_trace`-marked test that forgets the
  `rewind_session` fixture now fails loudly instead of silently running
  live; `--rewind-record` records into a temp file and promotes it
  atomically only if the test passes, so a failed re-record can no longer
  clobber a good golden trace.
- Fix (critical): `fork(at=K, match="parallel"|"fuzzy")` no longer crosses
  the fork boundary — it could serve a stale post-`K` response, push an
  in-prefix call to a live (billable) call, or crash with `DivergenceError`
  instead of going live. Non-positional matchers now serve only from the
  `[0, K)` prefix and go live on a miss.
- Fix: `bytes` results now round-trip through replay (revived from their
  `__bytes_utf8__`/`__bytes_hex__` marker), instead of arriving as a dict.
- `fork(..., redact=...)` / `replay(..., redact=...)`: the redactor now also
  scrubs the live events a fork records for its suffix (and any live tail),
  so secrets in a forked run's fresh calls are redacted the same as the
  recorded prefix — closing a leak where `redact=` only covered replay.
- Fix: overlapping `patch_openai()`/`patch_litellm()` consumers are now
  reference-counted per target, so the *first* `unpatch()` no longer rips
  interception out from under a second consumer still recording/replaying;
  the original is restored only when the last consumer unpatches.
- Fix: `to_jsonable` caps recursion depth (marker instead of `RecursionError`)
  so a pathologically deep but finite payload can't crash recording.
- Fix: the CLI tolerates a redactor-reshaped error dict and a non-finite
  timestamp instead of crashing with `KeyError`/`OverflowError`.
- pytest plugin: its tests no longer double-register the plugin when the
  package is installed (so `pip install -e .[dev] && pytest` passes).
- Docs: clarified that raw OS threads need `contextvars.copy_context()` to
  see the session (asyncio and `asyncio.to_thread` propagate it).
- Fix: concurrent async calls are flushed to disk in completion order but
  carry call-start seqs; `Trace.load` (and `Session.close`) now re-sort
  by seq, so a healthy concurrent run no longer fails strict replay.

- Async auto-patching: `AsyncCompletions.create` (AsyncOpenAI) and
  `litellm.acompletion` are patched alongside their sync twins.
- Streaming record/replay: `stream=True` calls are recorded as their chunk
  sequence and replayed as a fake stream of revived `ChatCompletionChunk`
  objects — sync and async, openai and litellm.
- Lazy, abort-safe streaming: chunks are recorded as the agent consumes
  them instead of eagerly draining the stream. Aborting (`break`,
  `.close()`, exception) closes the live HTTP stream — you stop paying —
  and the trace keeps exactly the consumed chunks, flagged with a
  truncation marker. Abandoned streams are finalized at session close;
  patched streaming calls with no active session pass through untouched.
- Hardened `RawResponseShim`: replayed raw-response objects now expose the
  full `LegacyAPIResponse` surface (`status_code`, `headers`, `text`,
  `content`, `json()`, `read()`, `elapsed`, `request_id`, ...); unknown
  attributes raise a diagnostic `AttributeError` naming rewind replay.
- CLI timestamps: `rewind show` (listing and interactive stepper) prints a
  wall-clock `HH:MM:SS.mmm` column per event; `rewind stats` reports when
  the trace was recorded.
- `match="parallel"`: identity-based (exact-fingerprint) matching for
  concurrent tool calls; order-independent, duplicate-safe (FIFO), still
  exact like `strict`.
- Embeddings extra: `pip install agent-rewind[embeddings]` +
  `rewind.use_embedding_similarity()` switches fuzzy matching to semantic
  (sentence-embedding cosine) similarity.
- Example: `async_streaming_demo.py` (real AsyncOpenAI client streaming
  over SSE, recorded with zero code changes, replayed offline).
- `with_raw_response` support: LangChain-style raw-response calls are
  detected (X-Stainless-Raw-Response header), the parsed completion is
  recorded, and replay serves a `.parse()`-compatible shim.
- SDK sentinel stripping: `NotGiven`/`Omit` kwargs (passed by the OpenAI
  Agents SDK) are dropped from recorded requests instead of triggering
  `LossySerializationWarning`.
- Framework validation examples: `langgraph_demo.py` (unmodified LangGraph
  ReAct agent) and `openai_agents_demo.py` (unmodified OpenAI Agents SDK
  agent, async) — both record live and replay offline with
  `patch_openai()` as the only hook.
- Concurrency stress example: `parallel_agents_demo.py` — three OpenAI
  Agents SDK agents via `asyncio.gather`, parallel tool_calls, multi-turn
  dependencies, random server latency; replayed offline out-of-order via
  `match="parallel"`.
- Time-travel example: `time_travel_demo.py` — 12-step pipeline forked at
  two different steps with changed inputs (cascade shown via
  `diff_traces`), plus strict-vs-fuzzy handling of a tampered replay
  input.

## 0.3.0 (internal, never published)

- `@rewind.memory`: third event kind for external state reads (vector
  stores, Redis). Kind is a hard replay boundary; `rewind stats` reports
  llm/tool/memory separately.
- pytest plugin (`pytest11` entry point): `@pytest.mark.rewind_trace(path)`
  + `rewind_session` fixture replay golden traces offline;
  `pytest --rewind-record` re-records them live.
- Provider auto-patching: `patch_openai()`, `patch_litellm()`,
  `auto_patch()`, `integrations.patched()` context manager. Reversible,
  idempotent, passthrough without an active session. Replay revives
  recorded JSON into SDK types (`ChatCompletion` / `ModelResponse`) so
  frameworks see identical shapes live and offline.
- Live debugger hooks: `replay(path, break_at=K)` pauses the agent
  mid-flight in the Python debugger at step K; `on_step=callback` fires
  for every served event.
- Examples: `real_agent_demo.py` (real OpenAI SDK over HTTP),
  `smolagents_demo.py` (unmodified smolagents agent recorded/replayed;
  Ollama-ready).

## 0.2.0

- Fuzzy matching (`match="fuzzy"`): look-ahead window, similarity
  threshold, never crosses kind/name, never rewinds; pluggable similarity
  backend (`set_similarity`), zero-dep lexical default.
- `rewind diff`: LCS alignment over step identities,
  equal/changed/inserted/deleted, first-divergence report, CI exit code.
- `rewind show -i`: interactive stepper (stdlib only).

## 0.1.0

- Core record/replay/fork with `@rewind.llm` / `@rewind.tool`.
- JSON-lines trace format: versioned, crash-safe per-event flushing,
  torn-tail tolerant, git-diffable.
- Strict and ordered matchers; `DivergenceError` with unified diff.
- `ScriptedLLM` / `NeverCalled` test doubles; `rewind show|stats` CLI.
