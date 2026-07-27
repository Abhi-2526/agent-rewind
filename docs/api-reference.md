# API reference

Everything `rewind` exports, one line each. For a task-oriented introduction,
see the [README](../README.md).

## Sessions (context managers — each yields a `Session`)

| API | what it does |
|---|---|
| `record(path, *, meta=None, redact=None, normalize=None, externalize=None)` | record a live run to `path`, flushed per event; `meta` dict lands in the trace header; `redact` scrubs stored payloads; `normalize` drops volatile fields from each call's fingerprint (pass the same fn to `replay`/`fork`); `externalize` (byte threshold) stores big payloads content-addressed under `<path>.blobs/` — see [Big traces & multimodal runs](../README.md#big-traces--multimodal-runs) |
| `replay(path, *, match="strict", require_full_consumption=False, on_step=None, break_at=None, redact=None, normalize=None)` | replay offline; `match` is a strategy name (see [Replay matching strategies](../README.md#replay-matching-strategies)) or a configured `Matcher` instance; `require_full_consumption=True` fails the run if the trace isn't fully consumed; `redact` scrubs any live tail events; `normalize` must match the one used at record |
| `fork(path, *, at, match="strict", save_as=None, redact=None, normalize=None)` | serve steps `[0, at)` from the trace, then go live; `at=len(trace)` extends a finished run; `save_as` writes a new trace whose header carries `forked_from` provenance (and is itself replayable from step 0); `redact` scrubs the live-suffix events the fork records; `normalize` must match the one used at record |
| `current_session()` | the active `Session` (or `None`); lives in a `contextvars.ContextVar`, so asyncio tasks inherit it |
| `Session` | what the context managers yield: `.trace`, `.new_events` (live fork-suffix events), `.cursor`, `.mode` |

## Capture

| API | what it does |
|---|---|
| `@rewind.llm` / `@rewind.tool` / `@rewind.memory` | wrap any sync or async callable; optional `name=` overrides the recorded call name |
| `patch_openai()` | class-level patch of `Completions`/`AsyncCompletions` `.create`, `.parse`, `.stream(...)`, and `with_raw_response`, plus the **Responses API** (`Responses`/`AsyncResponses` `.create`, `.parse`, `.stream(...)`, `with_raw_response`) the OpenAI Agents SDK uses by default, plus **`embeddings.create`** (sync + async + streaming + raw); returns an `unpatch()` |
| `patch_anthropic()` | patches `Messages`/`AsyncMessages` `.create` (incl. `stream=True`) and the `messages.stream(...)` helper (sync + async); returns an `unpatch()` |
| `patch_litellm()` | patches `litellm.completion`/`acompletion` and `litellm.embedding`/`aembedding` (sync + async + streaming); returns an `unpatch()` |
| `patch_mistral()` | patches mistralai `chat.complete`/`chat.stream` and `embeddings.create` (sync + the SDK's `*_async` twins); returns an `unpatch()` |
| `patch_cohere()` | patches cohere v2 `chat`, `chat_stream`, `embed`, `rerank` on `ClientV2`/`AsyncClientV2` (construct clients AFTER patching) plus legacy v1 `Client`/`AsyncClient` `embed`/`rerank` (v1 `chat` not covered); returns an `unpatch()` |
| `patch_gemini()` | patches google-genai `models.generate_content`, `generate_content_stream`, `embed_content` (sync + `client.aio`); returns an `unpatch()` |
| `patch_groq()` | patches `Completions`/`AsyncCompletions` `.create` and `embeddings.create` (construct clients AFTER patching); returns an `unpatch()` |
| `patch_together()` | patches `CompletionsResource`/`AsyncCompletionsResource` `.create` and `EmbeddingsResource`/`AsyncEmbeddingsResource` `.create` (construct clients AFTER patching); returns an `unpatch()` |
| `patch_fireworks()` | patches `CompletionsResource`/`AsyncCompletionsResource` `.create` (chat only — no embeddings resource); returns an `unpatch()` |
| `patch_mcp()` | patches `mcp.ClientSession` `.call_tool` (a `tool` event), `.list_tools` (`tool`), `.read_resource` (`memory`); returns an `unpatch()` |
| `patch_thread_pool()` | copy the submitting thread's context into stdlib `ThreadPoolExecutor` workers so calls in `submit`/`map` are recorded (replay with `match="parallel"`); returns an `unpatch()`. asyncio & context-copying frameworks (LangChain) don't need it |
| `auto_patch(*providers)` | patch every installed provider SDK, or just the named ones (`"openai"`, `"anthropic"`, `"litellm"`, `"mistral"`, `"cohere"`, `"gemini"`, `"groq"`, `"together"`, `"fireworks"`, `"mcp"`); returns one `unpatch()` for everything |
| `rewind.integrations.patched(*providers)` | context-managed `auto_patch`: patch on entry, restore on exit |

All patchers are idempotent, reversible, reference-counted (the original is
restored only when the last overlapping consumer unpatches), and a no-op
passthrough when no session is active.

## Traces and events

| API | what it does |
|---|---|
| `Trace` | a recorded trace: `Trace.open(path)` (lazy — skeleton in memory, bodies hydrate on access; what `replay`/`fork`/CLI use), `Trace.load(path)` (eager), `.dump(path)`, `.events`, `.meta`, `.version`, `len()`, iterable |
| `Event` | one step: `.seq`, `.kind` (`llm`/`tool`/`memory`), `.name`, `.fingerprint`, `.request`, `.response`, `.error`, `.duration_ms`, `.ts`, `.live` |

## Diffing (programmatic — what `rewind diff` uses)

| API | what it does |
|---|---|
| `diff_traces(a, b)` | paths or `Trace` objects → `TraceDiff` via LCS alignment over step identities |
| `TraceDiff` | `.entries`, `.diverged`, `.first_divergence`, `.summary()` |
| `DiffEntry` | one aligned row: `.op` (`equal`/`changed`/`deleted`/`inserted`), `.a`, `.b`, `.similarity`, `.step` |
| `render_text(diff, *, context=1, verbose=False)` | the human-readable report the CLI prints |

## Accounting (programmatic — what `rewind stats` uses)

| API | what it does |
|---|---|
| `account(trace, *, prices=None)` | walk a trace's llm events → `Accounting`; `prices` (a `{model: ModelPrice}` map) is merged over the built-in table |
| `Accounting` | `.per_model` (sorted `ModelUsage` list), `.total_input_tokens`, `.total_output_tokens`, `.total_tokens`, `.total_cost`, `.calls_without_usage`, `.unpriced_models` |
| `ModelUsage` | per model: `.model`, `.calls`, `.calls_with_usage`, `.calls_without_usage`, `.input_tokens`, `.output_tokens`, `.total_tokens`, `.priced`, `.cost` |
| `ModelPrice(input, output)` | USD per 1,000,000 tokens |
| `DEFAULT_PRICES` | the built-in, approximate, overridable price table |

## Similarity (fuzzy matching backend)

| API | what it does |
|---|---|
| `StrictMatcher` / `OrderedMatcher` / `FuzzyMatcher(threshold=0.6, window=8)` / `ParallelMatcher` | the strategy classes behind the `match=` names; pass a configured instance (or your own `Matcher` implementation) to `replay`/`fork` |
| `set_similarity(fn)` | install any `(a, b) -> float in [0, 1]` as the backend |
| `lexical_similarity` | the zero-dep default: difflib ratio blended with token-set Jaccard |
| `use_embedding_similarity(model_name=..., *, cache_size=2048)` | semantic cosine over sentence embeddings; requires `agent-rewind[embeddings]` |

## Test doubles

| API | what it does |
|---|---|
| `ScriptedLLM(script)` | fake model that plays a script; items are values (returned), Exceptions (raised), or callables (called with the request); tracks `.calls`, `.remaining` |
| `NeverCalled(label=...)` | raises `LiveCallDuringReplay` if any live call reaches it — proof a replay stayed offline |

## Errors and warnings

| API | raised / emitted when |
|---|---|
| `RewindError` | base class for all rewind errors |
| `DivergenceError` | replay can't match an incoming call; carries `.step`, `.reason`, `.expected`, `.got` plus a unified diff and a fix hint |
| `ReplayedError` | replay re-raises an error that occurred at record time (`.original_type`, `.original_message`, `.step`). When the original exception class resolves, the raised instance also subclasses it (and carries scalar attrs like `.status_code`), so an agent's `except ProviderError: retry()` recovery reproduces on replay — including errors raised mid-stream, which replay after the same chunks the agent originally consumed |
| `TraceFormatError` | missing, corrupt, empty, or newer-format trace file |
| `ScriptExhausted` | a `ScriptedLLM` ran out of scripted responses |
| `LiveCallDuringReplay` | a `NeverCalled` double was reached during replay |
| `LossySerializationWarning` | a value was recorded as its `repr` (emitted at record time) |
| `ReviveFallbackWarning` | replay served a raw dict because the recorded payload couldn't be revived into its SDK type (SDK missing at replay time, or its internals changed); fires once per payload type |
| `PatchGapWarning` | `patch_*()` could not hook an SDK surface it expected (the installed SDK's layout moved), or detected at patch time that replay revival would degrade; fires once per gap |
| `FuzzyMatchWarning` | fuzzy replay served an approximate or out-of-position match |
| `ReplayDriftWarning` | `match="ordered"` served a response for a drifted request |
| `UnconsumedEventsWarning` | replay ended with recorded events left unconsumed |

## CLI

| command | what it does |
|---|---|
| `rewind show <trace> [-v] [-i]` | list every step; `-v` adds request/response previews; `-i` opens the interactive stepper (`n`/`p`/`j <step>`/`q`) |
| `rewind stats <trace>` | recording timestamp, event counts by kind, error count, total recorded live time, first error |
| `rewind diff <a> <b> [-v] [-c N]` | semantic diff with first-divergence report; `-c` sets context steps; **exit code 1 on divergence** (CI gate) |
| `rewind compact <trace> [-o PATH] [--force]` | gzip a finished trace for archival (10–50× on repeated-history runs); loads transparently everywhere. Refuses to write over its own input, or over an existing file without `--force` |
