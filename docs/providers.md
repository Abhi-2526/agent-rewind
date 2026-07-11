# Provider coverage

What exactly each `patch_*()` hooks, which SDKs are safe to assume are
covered indirectly, and which ones aren't. For the quick version, see the
[provider table in the README](../README.md#supported-providers).

## What each native patcher covers

`patch_openai()` covers `chat.completions` `.create`, `.parse` (structured
output), `.stream(...)`, and `with_raw_response` (on both `.create` and
`.parse` — the path LangChain/LangGraph use for structured output). It also
covers the **Responses API** — `responses.create` (streaming and not),
`responses.parse` (structured output), the `responses.stream(...)` helper, and
`with_raw_response` on both — which is what the OpenAI Agents SDK uses by
default.

`patch_anthropic()` covers `messages.create` (including `with_raw_response`)
and the `messages.stream(...)` helper (sync + async, with
`get_final_message()`), plus the **beta Messages namespace**
(`beta.messages.create`, sync + async, streaming + `with_raw_response`) that
pydantic-ai and other frameworks use by default.

**Embeddings are recorded too** — `patch_openai()` covers
`embeddings.create` (sync + async + `with_raw_response`; the retrieval half
of a RAG agent previously embedded LIVE during replay), and `patch_litellm()`
covers `litellm.embedding`/`aembedding`. Native providers:
`patch_mistral()` (chat `complete`/`stream`, `embeddings.create`, sync +
`_async`), `patch_cohere()` (v2 `chat`, `chat_stream`, `embed`, `rerank` on
`ClientV2`/`AsyncClientV2`, sync + async — construct Cohere clients *after*
patching; the SDK re-binds chat methods per instance at construction — plus
the legacy v1 `Client`/`AsyncClient` `embed`/`rerank`, still the integration
path for older agent code; v1 `chat` is deliberately not covered, a
deprecated endpoint), and `patch_gemini()`
(google-genai `generate_content`, `generate_content_stream`, `embed_content`,
sync + `client.aio`; the legacy `google-generativeai` package is not
covered).

**Groq, Together AI, and Fireworks are natively covered too** — each ships
its own dedicated SDK (`groq`, `together`, `fireworks-ai`) built by the same
Stainless codegen openai's own SDK uses, so each patcher is a thin
instantiation of the same `_Surface` machinery: `patch_groq()` (`chat.
completions.create` incl. `stream=True`/`with_raw_response`, plus
`embeddings.create`) and `patch_together()` (same shape; Together's codegen
suffixes resource classes with `Resource` and names its embedding type
`Embedding`, not `CreateEmbeddingResponse` — construct clients *after*
patching for both, same instance-rebinding rule as Cohere above).
`patch_fireworks()` covers chat only — Fireworks ships no embeddings
resource at all — and has its own naming trap: `fireworks.types.
CompletionCreateResponse` (top-level) is the *legacy* `/v1/completions`
type; the real chat completion type of the same short name lives under
`fireworks.types.chat`. All three needed one shared fix along the way: Groq/
Together/Fireworks's newer Stainless codegen stamps the raw-response header
value `"raw"`, where openai's own SDK stamps `"true"` — the shared
`with_raw_response` detection all four patchers use now accepts both.

`patch_mcp()` records Model Context Protocol
`ClientSession.call_tool`/`list_tools`/`read_resource`. Provider SDKs are
optional installs: `pip install agent-rewind[openai]` (or `[anthropic]`,
`[mistral]`, `[cohere]`, `[gemini]`, `[groq]`, `[together]`, `[fireworks]`,
`[mcp]`).

Patching is idempotent, reversible (`unpatch = patch_litellm()`), and a
no-op passthrough when no session is active. Overlapping consumers are
reference-counted: if two call sites patch the same provider, interception
survives until the *last* `unpatch()`. `rewind.integrations.patched()` is the
context-manager form.

## Already covered via `patch_openai()` + `base_url` — with one sharp exception

The patch is class-level (it replaces `Completions.create` etc. on the
class, not per instance), so it doesn't care what `base_url` points at or
whether the class is subclassed — **verified end-to-end** for `AzureOpenAI`
specifically (constructed with `azure_endpoint`/`api_version`, a genuinely
different request path from public OpenAI): real MockTransport round-trip,
offline replay, zero code changes. The same mechanism covers any provider
reached by pointing the *openai* SDK's `base_url` at it: **DeepSeek,
OpenRouter, Ollama's `/v1`, vLLM** are safe bets here — that's their primary
documented Python access pattern, with no competing first-party SDK pulling
integrations away from it.

**The trap**: Groq, Together AI, Fireworks, and **xAI** each *also* ship
their own dedicated Python package (`groq`, `together`, `fireworks-ai`,
`xai-sdk`) with its own client classes — a completely separate hierarchy
`patch_openai()` never touches. Agent code that constructs one of these
directly needs the matching native patcher: `patch_groq()`/
`patch_together()`/`patch_fireworks()` above (`pip install
agent-rewind[groq]`, etc., not relying on the `base_url` path). **Check
which client your LangChain setup actually builds before assuming** —
confirmed by reading each integration's source: `langchain_groq.ChatGroq`
and `langchain_fireworks.ChatFireworks` construct the real `groq`/
`fireworks` SDK clients (`patch_groq()`/`patch_fireworks()` apply), but
`langchain_together.ChatTogether` constructs a plain
`openai.OpenAI(base_url=<together's endpoint>)` — it never touches the
`together` package at all, so it's already covered by `patch_openai()`
and `patch_together()` is irrelevant to it (only matters if you call the
`together` SDK directly). **xAI is the one still in the trap**: `xai_sdk.
Client` has its own class tree rooted at `xai_sdk.client.BaseClient`
(confirmed by inspection — not a subclass of `OpenAI`), and it's
gRPC/protobuf-based end to end, not httpx — `chat.create()` doesn't even
perform an RPC itself (it returns a stateful builder; the network call
happens later in `.sample()`/`.stream()`), and responses are raw protobuf
messages, not pydantic models. That's a genuinely different mechanism from
every other provider here, not just a new instantiation of the existing one
— designed in [`xai-design.md`](xai-design.md), not yet built.

**Not covered: batch/job-based embedding APIs** (OpenAI's Batch API,
Cohere's `embed_jobs`) — upload-a-file-then-poll-for-results workflows,
architecturally distinct from the single request/response calls the
`_Surface` mechanism targets. Wrap the polling loop's result-fetch step
with `@rewind.tool` if you need one recorded.

Note the **`[embeddings]` extra is unrelated to provider embedding
recording** above — it installs `sentence-transformers` for
`use_embedding_similarity()`, the semantic *fuzzy-matching* backend. Recording
`embeddings.create()` calls needs no extra at all; it's covered by
`patch_openai()`/`patch_litellm()` like any other surface.

## Compatibility

Auto-patching necessarily hooks SDK internals — class methods, the
instance-attribute `create` the openai streaming wrapper sets, and the SDKs'
private lenient parsers (`openai._models.construct_type` /
`anthropic._models.construct_type`, used to revive recorded payloads exactly
the way the SDK parses wire responses). Those internals are not stable public
API, so rewind is explicit about what happens when they move:

- **Tested against**: openai 1.40 → 2.45, anthropic 0.18 → 0.116,
  litellm 1.91, mistralai 1.5 → 2.6 (both the 1.x flat and 2.x namespaced
  layouts are exercised), cohere 6.1 → 7.0, google-genai 1.50 → 2.11,
  groq 0.37 → 1.5, together 2.0 → 2.22, fireworks-ai 1.2, mcp
  1.28 (the full provider test suite runs against BOTH ends of each range,
  not just the newest — the version floors in `pyproject.toml`'s extras are
  the ones actually verified this way, not guessed; older releases either
  lack the targeted API — e.g. cohere's v2 client before ~5.9, together's
  pre-2.0 `ChatCompletions` architecture, or google-genai's mock-transport
  injection before ~1.50 — or, for cohere 5.9–5.13 specifically, have a
  self-inconsistent `model_dump()`/`construct_type()` round-trip for one
  field, an upstream SDK bug rather than a rewind gap). A scheduled
  `sdk-canary` CI job re-runs the suite against the *latest* SDK releases to
  catch upstream movement early.
- **If a layout moves**, nothing fails silently: `patch_*()` emits a
  `PatchGapWarning` at patch time naming each surface it could not hook (and
  a revival canary warns if `construct_type` is gone); any call through an
  unhooked path additionally warns at call time; failed revival serves the
  recorded dict with a `ReviveFallbackWarning` instead of a mystery crash.
- Old SDKs degrade quietly by design: a namespace that predates a feature
  (e.g. anthropic's beta Messages, the Responses API) is skipped without
  noise — warnings are reserved for layouts that *should* be there and
  aren't.

## Roadmap

- **xAI** — design only, see [`xai-design.md`](xai-design.md). A real
  mechanism gap (gRPC/protobuf, stateful builder), not just a new `_Surface`
  instantiation.
- **AWS Bedrock** — design only, see [`bedrock-design.md`](bedrock-design.md).
  A `botocore`-level hook, deliberately outside the `_Surface` mechanism
  (boto3 builds client methods per instance, not as class attributes).
- **Legacy `google-generativeai`** — not planned; the unified `google-genai`
  SDK (already covered) is Google's own recommended replacement.
