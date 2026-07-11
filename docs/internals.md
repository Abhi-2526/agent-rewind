# Design notes & internals

How rewind is built, for anyone extending it, auditing it, or just curious.
For task-oriented usage, see the [README](../README.md).

## Trace format

- Traces are JSON-lines: human-readable, git-diffable, versioned header,
  tolerant of a torn final line (recorder crash), strict about corruption
  elsewhere.
- Non-JSON-able values are recorded as their `repr` with a
  `LossySerializationWarning` **at record time** — you find out about fidelity
  loss while you can still fix it. (`bytes` keep their exact contents, stored
  tagged as UTF-8 or hex rather than a repr; pydantic models and dataclasses
  are converted structurally.)

## Determinism of identity

A call's fingerprint must be identical in every process, or a valid
record-now/replay-later run would spuriously diverge. Anything whose default
string form is process-dependent is therefore canonicalized before it reaches
the fingerprint: a `set`/`frozenset` becomes a **sorted list** (its native
order is hash-derived, and CPython randomizes string hashing per process),
memory addresses in a `repr` are normalized away, and a non-string dict
**key** (a `frozenset`, a custom object) is stringified through the same
ladder rather than a raw `str(key)`. Like tuple→list, set→sorted-list is a
type change, not a value change — a tool that *returns* a set replays as a
sorted list.

## Concurrency model

The session lock covers only the stateful core — the replay match decision,
reserving a call's seq, and appending its finished event. Request
canonicalization (including your `redact=` callable) runs before it, and the
live call plus replay delivery (`on_step`, a `break_at` debugger pause,
raising a replayed error) run after it — so concurrent calls (async tasks or
threads) really overlap, a slow synchronous call can't stall the event loop,
and sitting at a breakpoint doesn't freeze other threads' calls. Events land
in completion order carrying call-start seqs and are re-sorted by seq on
load; replaying concurrent calls deterministically is what `match="parallel"`
is for. The active session propagates via a `ContextVar` (asyncio-native);
raw threads must copy the context in (see the README's async section).

## Redaction and identity

The redactor runs on the stored request/response *and* on recorded error
dicts, but a call's replay identity (fingerprint) is taken over the
un-redacted request — so scrubbing a payload never makes a trace fail to
replay. Pass `redact=` to `fork()`/`replay()` too and it scrubs the live
events they record for a fork's suffix (or any live tail), so a forked run's
fresh calls are redacted the same as the recorded prefix.

## Replay matching, in more depth

The four `match=` strategies (see the README's
[Replay matching strategies](../README.md#replay-matching-strategies) table)
are pluggable: `match=` also accepts a configured matcher instance —

```python
with rewind.replay("run.rewind", match=rewind.FuzzyMatcher(threshold=0.8, window=16)):
    ...
```

`StrictMatcher`, `OrderedMatcher`, and `ParallelMatcher` are exported too, and
anything implementing the `Matcher` protocol works — the strategy layer is
deliberately pluggable. One extra contract for `fork()`: a custom matcher
that declares `positional = False` must also provide
`serve_prefix(cursor, kind, name, fp, request, trace, limit)` returning the
recorded event to serve or `None` to go live — non-positional matching has no
cursor to compare against the fork boundary; see `FuzzyMatcher`/
`ParallelMatcher` for reference implementations.

Similarity is a pluggable backend (`rewind.set_similarity(fn)`); the default
is a zero-dependency lexical scorer. For semantic matching — paraphrased
prompts that share meaning but not words:

```python
# pip install agent-rewind[embeddings]
rewind.use_embedding_similarity()   # cosine over sentence embeddings
```

The default model is `all-MiniLM-L6-v2` (override with `model_name=`);
embeddings are LRU-cached per unique request (`cache_size=2048`), so long
traces encode each distinct request once.

Fuzzy matching never crosses kind (`llm`/`tool`) or call name, never rewinds
to a consumed event, and refuses matches below its threshold (default 0.6,
searched within an 8-event look-ahead window).

Parallel matching exists because concurrent tool calls complete in a
different order every run; positional matching would call that divergence.
It is still exact (payload drift raises `DivergenceError`, like `strict`) —
just order-free.

## Scale characteristics

Trace size is driven by payload *bytes*, not step count — 5,000 text events
(~22 MB) load in ~0.1 s and strict-replay in ~0.5 s. Record-time
canonicalization still walks the full payload once per call (sha256 + JSON
of a 1 MB image ≈ ~5 ms), which is the price of exact fingerprints. Request
**delta-encoding** was considered and rejected: it would break the format's
core properties (human-inspectable, git-diffable, torn-line tolerant — one
corrupt line would poison every later request), and blob externalization +
gzip compaction already deliver the size win without that semantic risk.
