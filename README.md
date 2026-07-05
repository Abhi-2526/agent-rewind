# rewind

**Record, replay, and time-travel-debug LLM agent runs.**

Agents fail at step 37 of 40 and all you have is logs. `rewind` records every
LLM and tool call of a run to a portable trace file, replays the run
deterministically offline (no API key, $0), lets you *fork* a run at any step
to test an intervention, and turns recorded traces into free CI tests.

- **Zero dependencies.** The core is pure stdlib.
- **Crash-safe.** Events are flushed per call; a crashed run still leaves a usable trace.
- **Divergence as a feature.** When a replayed run escapes its trace, the error tells you the exact step, with a diff.

## Install

```
pip install agent-rewind        # import name: rewind
```

Zero runtime dependencies. Python 3.10+.

## Quickstart

```python
import rewind

@rewind.llm
def call_model(**request):
    return client.chat.completions.create(**request)

@rewind.tool
def search(query: str) -> dict:
    return search_api(query)

@rewind.memory
def recall(query: str) -> list[str]:
    return vector_store.query(query)   # external state reads are events too

# 1. Record a live run
with rewind.record("run.rewind"):
    agent.run("find me a flight")

# 2. Replay it -- fully offline, deterministic, free
with rewind.replay("run.rewind"):
    agent.run("find me a flight")

# 3. Time-travel: history up to step 23, live (with your fix) after
with rewind.fork("run.rewind", at=23, save_as="fixed.rewind") as session:
    agent.run("find me a flight")
print(session.new_events)  # what happened after the intervention
```

### Zero code changes: auto-patching

Don't want decorators? Patch the SDK itself — works with any framework
built on `openai` or `litellm` (smolagents, etc.):

```python
import rewind
rewind.patch_litellm()          # or patch_openai(), or auto_patch()

with rewind.record("run.rewind"):
    agent.run("task")           # unmodified framework agent

with rewind.replay("run.rewind"):
    agent.run("task")           # same run, offline; responses are revived
                                # into real SDK types, so resp.choices[0]
                                # works identically
```

Patching is idempotent, reversible (`unpatch = patch_litellm()`), and a
no-op passthrough when no session is active. `rewind.integrations.patched()`
is the context-manager form.

### Async and streaming

Async is supported everywhere: the decorators wrap `async def` functions
transparently, and the patches cover `AsyncOpenAI` and `litellm.acompletion`
too. Sessions live in a `contextvars.ContextVar`, so concurrent asyncio
tasks inherit the right session and unrelated tasks don't leak into each
other's traces.

`stream=True` works on both paths, and recording is **lazy**: chunks are
written to the trace as your agent consumes them, not up front. Abort a
stream halfway (`break`, `.close()`, an exception) and the HTTP connection
closes with it — you stop paying for tokens, and the trace records exactly
the chunks the agent saw, marked truncated. At replay time the same chunks
come back as a fake stream of real `ChatCompletionChunk` objects —
`async for` over a replayed stream is indistinguishable from the live one.
(Content is identical; only chunk *timing* differs while recording.)

### Redacting secrets

```python
def scrub(payload):                    # any callable: payload -> payload
    if isinstance(payload, dict):
        payload.pop("api_key", None)
    return payload

with rewind.record("run.rewind", redact=scrub):
    ...
```

Redaction runs before anything touches disk.

Inspect traces from the terminal:

```
$ rewind show run.rewind -v          # dump every step
$ rewind show run.rewind -i          # interactive stepper: n / p / j <step> / q
$ rewind stats run.rewind
$ rewind diff a.rewind b.rewind      # where did two runs diverge? exit 1 if they did
```

`rewind diff` aligns two runs semantically (LCS over step identities), marks
each step `equal`/`changed`/`inserted`/`deleted`, and points at the **first
divergence** — the step where the model answered differently and everything
downstream followed. The exit code makes it a one-line CI regression gate.

## Replay matching strategies

| mode | behavior | use for |
|---|---|---|
| `strict` | request must match the recording exactly; drift raises `DivergenceError` with a diff | CI / regression tests |
| `ordered` | serve by position, warn on payload drift | exploratory debugging after code changes |
| `fuzzy` | serve the most similar recorded request within a look-ahead window; warns on approximate matches and skipped steps | replaying old traces against refactored agents |
| `parallel` | serve by request *identity* (exact fingerprint), order-independent; identical duplicates served FIFO | agents that fire tools concurrently (`asyncio.gather`, thread pools) |

Fuzzy matching never crosses kind (`llm`/`tool`) or call name, never rewinds
to a consumed event, and refuses matches below its threshold (default 0.6,
`FuzzyMatcher(threshold=...)`). Similarity is a pluggable backend
(`rewind.set_similarity(fn)`); the default is a zero-dependency lexical
scorer. For semantic matching — paraphrased prompts that share meaning but
not words — install the extra and switch backends in one line:

```python
# pip install agent-rewind[embeddings]
rewind.use_embedding_similarity()   # cosine over sentence embeddings
```

Parallel matching exists because concurrent tool calls complete in a
different order every run; positional matching would call that divergence.
It is still exact (payload drift raises `DivergenceError`, like `strict`) —
just order-free.

## Testing agents with recorded traces

```python
def test_flight_agent_regression():
    backend.impl = rewind.NeverCalled()      # prove no live calls happen
    with rewind.replay("traces/flight.rewind"):
        result = agent.run("find me a flight")
    assert "SFO" in result["final"]
```

`ScriptedLLM` (a scriptable fake model) and `NeverCalled` are exported for
exactly this: deterministic agent tests without an API key.

## Breakpoints: stop the agent mid-flight

```python
with rewind.replay("run.rewind", break_at=2):
    agent.run("find me a flight")
```

When step 2 is served, the agent pauses inside `breakpoint()` — its real
frames, message lists, and local state live on the stack, while the model
behind it is a file. Inspect anything, for as long as you like, at $0, and
re-run to this exact point forever. `on_step=callback` fires for every
served event if you want programmatic hooks instead. Because replay is
deterministic and in-process, ordinary `pdb` breakpoints in your own agent
code also hit the same way every run.

### The pytest plugin: golden traces in one marker

```python
@pytest.mark.rewind_trace("traces/flight.rewind")
def test_flight(rewind_session):
    result = run_agent("find me a flight")
    assert "SFO" in result["final"]
```

Plain `pytest` replays the trace offline. `pytest --rewind-record` runs
marked tests live and (re-)records their golden traces — the cassette
workflow with one flag. Relative paths resolve next to the test file.

## LLM / tools / memory: what gets captured

rewind records the **nondeterminism boundary**, not your agent:

- **LLMs** — `@rewind.llm` wraps any provider callable; requests/responses
  are opaque JSON. Or skip the decorator: `rewind.auto_patch()` intercepts
  the `openai` and `litellm` SDKs directly (zero code changes, reversible,
  passthrough when no session is active).
- **Tools** — `@rewind.tool` wraps any side-effecting callable: HTTP, DBs,
  shell, MCP. Exceptions are recorded and replayed too (`ReplayedError`).
- **Memory** — in-process state (message history, scratchpads) needs no
  capture: it's deterministic given the same llm/tool responses. External
  memory (vector stores, Redis) *is* a nondeterminism source — wrap reads
  with `@rewind.memory`, so `stats`/`diff` can separate "the model changed
  its answer" from "retrieval returned different context".

## Runnable examples

- `examples/real_agent_demo.py` — the real OpenAI SDK against a local stub
  server: records a tool-calling run, kills the server, replays offline,
  then diffs a regressed run. `BASE_URL`/`MODEL`/`OPENAI_API_KEY` env vars
  point it at Ollama or a hosted endpoint.
- `examples/smolagents_demo.py` — an **unmodified smolagents agent**
  captured via one `patch_litellm()` call. `REPLAY=1` re-runs it offline;
  `USE_OLLAMA=1 MODEL=llama3.2` runs it against a local Ollama model.
- `examples/async_streaming_demo.py` — a real **AsyncOpenAI** client
  **streaming over HTTP (SSE)**, captured by `patch_openai()` with zero
  code changes, then replayed chunk-for-chunk with the server gone.
- `examples/langgraph_demo.py` — an **unmodified LangGraph ReAct agent**
  (`create_react_agent` + `ChatOpenAI`) recorded live and replayed with
  the server down. Exercises the `with_raw_response` path LangChain uses
  internally.
- `examples/openai_agents_demo.py` — an **unmodified OpenAI Agents SDK
  agent** (`Agent` + `Runner`, fully async) recorded and replayed offline
  via the same single `patch_openai()` call.
- `examples/parallel_agents_demo.py` — the stress test: **three agents
  running concurrently** (`asyncio.gather`) with parallel tool_calls and
  multi-turn data dependencies, against a randomly-latent server so the
  trace order is scrambled. Replayed offline with `match="parallel"`,
  which serves each request by identity regardless of interleaving.
- `examples/time_travel_demo.py` — a 12-step pipeline agent recorded
  once, then interrogated: fork at step 5 with a changed input and watch
  the cascade in `diff`; fork at step 11 and reuse 11 of 12 steps; tamper
  with a replayed input and see strict matching raise `DivergenceError`
  while fuzzy matching absorbs it with a warning.

## Design notes

- Traces are JSON-lines: human-readable, git-diffable, versioned header,
  tolerant of a torn final line (recorder crash), strict about corruption
  elsewhere.
- Non-JSON-able values are recorded as their `repr` with a
  `LossySerializationWarning` **at record time** — you find out about fidelity
  loss while you can still fix it.
- Secrets: pass `redact=` to `record()`; redaction runs before anything
  touches disk.
- Concurrency: recording serializes events in completion order; replaying
  concurrent calls deterministically is what `match="parallel"` is for.

## Status

v0.4 — record/replay/fork, strict/ordered/fuzzy/parallel matching,
`rewind diff`, interactive stepper, pytest plugin, `@rewind.memory`,
OpenAI/litellm auto-patching (sync + async + streaming), mid-flight
breakpoints (`break_at`/`on_step`), optional embedding similarity
(`agent-rewind[embeddings]`).
Roadmap: MCP proxy recording, `patch_anthropic()`, full-screen TUI.

## License

MIT
