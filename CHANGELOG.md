# Changelog

## 0.4.0 (unreleased)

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

## 0.3.0 (unreleased)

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
