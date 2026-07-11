# Known limitations

Honest edges — none silent. If rewind can't do something, it warns or
raises and tells you why, rather than quietly returning wrong data.

- **`with_streaming_response.create(stream=True)` on the OpenAI Responses API
  IS recorded** — this is how the OpenAI Agents SDK's `Runner.run_streamed`
  streams (raw SSE), and it now records and replays fully offline. Other raw-SSE
  paths (`with_streaming_response.parse`, and anthropic's raw streaming) are
  still passed through with a `LossySerializationWarning`; use `.stream(...)`,
  `create(stream=True)`, or `with_raw_response` there. (`.create`, `.parse`,
  `.stream`, and `with_raw_response` are all covered.)
- **Raw stdlib thread pools need `patch_thread_pool()`.** A call in a
  `concurrent.futures.ThreadPoolExecutor` / `threading.Thread` worker starts with
  an empty context and is neither recorded nor replayed (a one-time
  `ThreadlessCallWarning` fires — never silent). Call `rewind.patch_thread_pool()`
  to copy the submitting thread's context into workers; then those calls record
  and replay offline (use `match="parallel"`, since completion order is
  nondeterministic). asyncio tasks and well-behaved frameworks that copy context
  themselves (e.g. LangChain's own `ContextThreadPoolExecutor`, verified) already
  work without it.
- **Volatile per-run fields in the request need `normalize=` (or `match="ordered"`/
  `"fuzzy"`).** A timestamp, uuid, or per-run id stamped into a prompt (or a
  framework field like the OpenAI Agents SDK's random `prompt_cache_key`) makes
  the replayed request never byte-match the recording, so default `strict`
  matching raises `DivergenceError`. Pass `normalize=fn` to `record()`/`replay()`/
  `fork()` — the same function on both — to drop those fields from a call's
  fingerprint *before* matching (the stored request keeps its real value); or
  replay with `match="ordered"` to serve by position. Verified end-to-end: a
  timestamped-prompt agent replays fully offline under `strict` with `normalize`,
  and the OpenAI Agents SDK under `match="ordered"`.
- **Lexical fuzzy matching over-matches very short arguments.** The default
  `match="fuzzy"` similarity is lexical; for tiny requests the constant request
  scaffolding can push unrelated short tool args over the threshold. Raise the
  threshold (`FuzzyMatcher(threshold=…)`) or switch to embeddings
  (`use_embedding_similarity()`) for short/structured requests.
- **Anthropic `messages.stream()` records the raw event stream.** The SDK's
  synthesized higher-level events (`text`, `thinking`, `citation`, …) are
  derived from the raw events and carry cumulative snapshots, so they aren't
  recorded (that would bloat the trace quadratically). Iterating a *replayed*
  stream yields the raw events; `text_stream`, `get_final_message()`, and
  `get_final_text()` replay exactly — prefer them for offline replay.
- **A replayed error reconstructs a bounded surface, not the live exception.**
  `except ProviderError:` catches it, and it carries the recorded scalars
  (`status_code`, `code`, `param`, `request_id`, structured `body`) plus a
  synthetic `e.response` shim exposing `status_code`, `headers` (so
  retry-after backoff logic reproduces), and the error body via
  `.text`/`.json()`. Anything richer — `e.response.request`, a live
  connection, provider-specific lazy properties — was never recordable and
  raises an `AttributeError` that says so, naming rewind. Loud, never wrong
  data.
- **Scale edges that remain** (see the README's *Big traces & multimodal
  runs* for what's solved): a trace's `.blobs/` directory must travel with
  the file — replay without it fails loudly, never silently; gzip-compacted
  traces load eagerly (no random access into a gzip stream); and record-time
  canonicalization still walks the full payload once per call (sha256 + JSON
  of a 1 MB image ≈ ~5 ms), which is the price of exact fingerprints.
- **A redactor must not RETURN rewind's internal marker sentinels.** If a
  `redact=` function returns a dict whose sole key is `__bytes_utf8__`,
  `__bytes_hex__`, or `__rewind_literal__`, that value is revived to `bytes` on
  replay. The redactor sees the JSON-able form (so it can scrub secrets inside
  pydantic models and objects), and its output is re-canonicalized without
  re-escaping — which can't tell a genuine bytes marker from a redactor-emitted
  look-alike. Don't emit those reserved keys from a redactor (return a normal
  string/dict); ordinary redaction is unaffected.

See [`providers.md`](providers.md) for provider-specific coverage caveats
and tested SDK version ranges.
