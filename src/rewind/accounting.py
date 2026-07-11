"""Token and cost accounting over a recorded trace.

Tokens are EXACT: they are summed from the `usage` block each provider
records on its response (OpenAI/litellm: ``prompt_tokens``/``completion_tokens``;
Anthropic: ``input_tokens``/``output_tokens``; streamed responses when the
usage chunk is present). Cost is a BEST-EFFORT estimate from a small built-in
price table (USD per 1M tokens) that is documented as approximate and fully
overridable -- provider prices change and vary by contract, so treat the
dollar figure as a ballpark, not a bill.

Calls with no recoverable usage (usage-less streams, errored calls, plain
non-dict responses) are counted as ``calls_without_usage`` and surfaced
explicitly -- never folded into a misleading zero.

Zero dependencies, stdlib only, matching the rest of rewind's core.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .trace import STREAM_KEY, Event, Trace


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1,000,000 tokens."""

    input: float
    output: float


# Approximate list prices (USD per 1M tokens). These are a convenience
# default, not a source of truth: model families change price faster than this
# library releases, so verify against provider pricing and override via
# `account(trace, prices=...)`, `rewind stats --price MODEL=IN/OUT`, or
# `--prices-file`. Keyed by a normalized model prefix; longest-prefix lookup
# means `gpt-4o-mini` never collides with `gpt-4o`, nor `gpt-4o` with `gpt-4`,
# and `price_for` refuses to let a digit-final key capture a DOTTED version
# bump (`gpt-4` is not a price for `gpt-4.1`). NOTE: prefix matching can only
# be as right as the keys present -- e.g. `gpt-4-1106-preview` (a Turbo model)
# needs its own key or it falls back to the base `gpt-4` price, so the common
# Turbo snapshots are listed explicitly below. A truly unknown model is
# reported `unpriced` rather than silently mis-priced only when NO key is a
# prefix. Cached-token discounts are intentionally not modeled (cached input
# billed at full rate) -- a documented approximation.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "claude-opus-4-8": ModelPrice(5, 25),
    "claude-opus-4-7": ModelPrice(5, 25),
    "claude-opus-4-6": ModelPrice(5, 25),
    "claude-opus-4-5": ModelPrice(5, 25),
    # Opus 4 / 4.1 predate the 4.5-era price cut; the bare "claude-opus-4" key
    # also covers the dated "claude-opus-4-20250514" snapshot (longer keys win
    # for 4-1 and 4-5..4-8).
    "claude-opus-4-1": ModelPrice(15, 75),
    "claude-opus-4": ModelPrice(15, 75),
    "claude-sonnet-5": ModelPrice(3, 15),
    "claude-sonnet-4-6": ModelPrice(3, 15),
    "claude-sonnet-4": ModelPrice(3, 15),
    "claude-haiku-4-5": ModelPrice(1, 5),
    "claude-fable-5": ModelPrice(10, 50),
    "claude-3-5-sonnet": ModelPrice(3, 15),
    "claude-3-5-haiku": ModelPrice(0.8, 4),
    "claude-3-opus": ModelPrice(15, 75),
    "claude-3-sonnet": ModelPrice(3, 15),
    "claude-3-haiku": ModelPrice(0.25, 1.25),
    "gpt-5-mini": ModelPrice(0.25, 2),
    "gpt-5-nano": ModelPrice(0.05, 0.4),
    "gpt-5": ModelPrice(1.25, 10),
    "gpt-4.1-mini": ModelPrice(0.4, 1.6),
    "gpt-4.1-nano": ModelPrice(0.1, 0.4),
    "gpt-4.1": ModelPrice(2, 8),
    "gpt-4.5": ModelPrice(75, 150),  # covers the -preview form
    "gpt-4o-mini": ModelPrice(0.15, 0.6),
    "gpt-4o": ModelPrice(2.5, 10),
    # Embedding models: input-only billing (an embedding call has no output
    # tokens; accounting records output 0 for them).
    "text-embedding-3-small": ModelPrice(0.02, 0),
    "text-embedding-3-large": ModelPrice(0.13, 0),
    "text-embedding-ada-002": ModelPrice(0.1, 0),
    # GPT-4 Turbo and its dated -preview snapshots are $10/$30, distinct from
    # the original gpt-4 ($30/$60); list each so prefix matching doesn't fold
    # them onto the base gpt-4 key.
    "gpt-4-turbo": ModelPrice(10, 30),
    "gpt-4-1106-preview": ModelPrice(10, 30),
    "gpt-4-0125-preview": ModelPrice(10, 30),
    "gpt-4-vision-preview": ModelPrice(10, 30),
    "gpt-4": ModelPrice(30, 60),
    "gpt-3.5-turbo": ModelPrice(0.5, 1.5),
    "o1-pro": ModelPrice(150, 600),
    "o1-mini": ModelPrice(1.1, 4.4),
    "o1": ModelPrice(15, 60),
    "o3-pro": ModelPrice(20, 80),
    "o3-mini": ModelPrice(1.1, 4.4),
    "o3": ModelPrice(2, 8),
    "o4-mini": ModelPrice(1.1, 4.4),
    "gemini-2.5-pro": ModelPrice(1.25, 10),
    "gemini-2.5-flash": ModelPrice(0.3, 2.5),
    "gemini-2.0-flash": ModelPrice(0.1, 0.4),
}

# Trailing provider-version suffix: a Vertex-style "@20251101" date tag.
_AT_DATE_RE = re.compile(r"@\d{6,}$")


@dataclass
class ModelUsage:
    """Per-model roll-up: exact tokens, best-effort cost."""

    model: str
    calls: int = 0
    calls_with_usage: int = 0
    calls_without_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    priced: bool = False
    input_cost: float = 0.0
    output_cost: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost(self) -> float:
        return self.input_cost + self.output_cost


@dataclass
class Accounting:
    """The whole-trace roll-up returned by `account()`."""

    per_model: list[ModelUsage] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    calls_without_usage: int = 0
    unpriced_models: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens


def normalize_model(name: str) -> str:
    """Strip provider prefix (`openai/…`, `anthropic/…`) and a Vertex `@date`
    tag, so a raw model string can be matched against the price table. Dated
    OpenAI/Anthropic snapshots (`gpt-4o-2024-08-06`) keep their tail and are
    resolved by longest-prefix in `price_for`, not here."""
    if not isinstance(name, str):
        return "unknown"
    n = name.strip()
    if "/" in n:  # provider prefix, e.g. litellm's "openai/gpt-4o"
        n = n.rsplit("/", 1)[1]
    n = _AT_DATE_RE.sub("", n)
    return n or "unknown"


def price_for(name: str, prices: dict[str, ModelPrice]) -> ModelPrice | None:
    """Longest-prefix price lookup over the (normalized) model name. Returns
    None when nothing in the table is a prefix of the model.

    A key that ends in a digit never captures a DOTTED version bump: `gpt-4.1`
    is a different family with its own pricing, so matching it to a `gpt-4` key
    would silently misbill by an order of magnitude. Dated snapshots continue
    with a dash (`gpt-4-0613`, `gpt-4o-2024-08-06`) and still match. Unpriced
    (None) is loud downstream; a wrong price is silent -- prefer loud."""
    n = normalize_model(name)
    best: ModelPrice | None = None
    best_len = -1
    for key, price in prices.items():
        if not n.startswith(key) or len(key) <= best_len:
            continue
        rest = n[len(key):]
        if rest and key and key[-1].isdigit() and rest.startswith("."):
            continue  # dotted version bump: a different family, not a snapshot
        best, best_len = price, len(key)
    return best


def extract_model(event: Event) -> str:
    """Resolve the model billed for this event.

    Precedence: the response's own `model` (the resolved/billed snapshot),
    then the request's `model` kwarg, then a litellm-style positional model
    string, then `"unknown"`. Every access is guarded so a redacted or
    foreign trace cannot crash accounting."""
    resp = event.response
    if isinstance(resp, dict):
        m = resp.get("model")
        if isinstance(m, str) and m:
            return m
        # Streamed response: the model rides on the chunks.
        chunks = resp.get(STREAM_KEY)
        if isinstance(chunks, list):
            for c in chunks:
                if isinstance(c, dict):
                    cm = c.get("model")
                    if isinstance(cm, str) and cm:
                        return cm
                    msg = c.get("message")
                    if isinstance(msg, dict):
                        mm = msg.get("model")
                        if isinstance(mm, str) and mm:
                            return mm
                    # Responses API stream events nest the Response object.
                    r = c.get("response")
                    if isinstance(r, dict):
                        rm = r.get("model")
                        if isinstance(rm, str) and rm:
                            return rm
    req = event.request
    if isinstance(req, dict):
        kwargs = req.get("kwargs")
        if isinstance(kwargs, dict):
            m = kwargs.get("model")
            if isinstance(m, str) and m:
                return m
        args = req.get("args")
        if isinstance(args, list) and args and isinstance(args[0], str):
            return args[0]
    return "unknown"


def _input_tokens(usage: dict[str, Any], base: Any) -> int:
    """Total input tokens for an Anthropic-or-OpenAI usage dict.

    NATIVE Anthropic reports prompt-cache reads/writes SEPARATELY from
    `input_tokens` (`cache_read_input_tokens`, `cache_creation_input_tokens`),
    and all three are billed as input, so they must be summed -- otherwise a
    cached system prompt (often the bulk of the input) vanishes from the count.
    We bill cache reads at the full input rate (a documented approximation).

    The cache-sum is applied ONLY when the base came from the native
    `input_tokens` key. When the base came from `prompt_tokens` -- OpenAI, or
    litellm which NORMALIZES Anthropic usage by folding the cache tokens INTO
    `prompt_tokens` while still echoing the raw cache fields top-level -- the
    cache is already included, so re-adding it would double count. OpenAI
    likewise reports cached tokens only informationally under
    `prompt_tokens_details`, never as these top-level keys."""
    if usage.get("input_tokens") is None:
        return _int(base)  # prompt_tokens base: cache already folded in
    return (
        _int(base)
        + _int(usage.get("cache_read_input_tokens"))
        + _int(usage.get("cache_creation_input_tokens"))
    )


def _tokens_from_usage(usage: Any) -> tuple[int, int] | None:
    """Pull (input, output) from a single usage dict, tolerant of the OpenAI
    (`prompt_tokens`/`completion_tokens`), Anthropic (`input_tokens`/
    `output_tokens` + cache fields), and google-genai
    (`prompt_token_count`/`candidates_token_count`) schemas. Recorded
    `total_tokens` is ignored: total is always input+output for one consistent
    definition."""
    if not isinstance(usage, dict):
        return None
    inp = usage.get("input_tokens")
    if inp is None:
        inp = usage.get("prompt_tokens")
    if inp is None:
        inp = usage.get("prompt_token_count")
    out = usage.get("output_tokens")
    if out is None:
        out = usage.get("completion_tokens")
    if out is None:
        out = usage.get("candidates_token_count")
    if inp is None and out is None:
        return None
    return (_input_tokens(usage, inp), _int(out))


def _int(v: Any) -> int:
    return int(v) if isinstance(v, (int, float)) else 0


def _tokens_from_stream(chunks: list[Any]) -> tuple[int, int] | None:
    """Recover usage from a recorded chunk list. OpenAI/litellm streams only
    carry usage (on a trailing choices-less chunk) when the caller passed
    `stream_options={"include_usage": True}`; Anthropic streams split it
    across `message_start` (input) and the last `message_delta` (output)."""
    # OpenAI/litellm: usage on a trailing choices-less chunk (standard) or
    # cumulative on EVERY chunk (vLLM/SGLang continuous_usage_stats). Take the
    # LAST usage-bearing chunk so a cumulative stream reports final totals, not
    # the first partial; for standard streams there is only one, so last==first.
    got: tuple[int, int] | None = None
    for c in chunks:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t in ("message_start", "message_delta"):
            continue  # anthropic events: handled below
        u = _tokens_from_usage(c.get("usage") or c.get("usage_metadata"))
        if u is None and t == "response.completed":
            # OpenAI Responses API stream (what the Agents SDK records): the
            # terminal event nests the full Response object, so usage rides at
            # chunk["response"]["usage"], never top-level.
            r = c.get("response")
            if isinstance(r, dict):
                u = _tokens_from_usage(r.get("usage"))
        if u is not None:
            got = u
    if got is not None:
        return got
    # Anthropic event stream.
    inp: int | None = None
    out: int | None = None
    for c in chunks:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t == "message_start":
            u = c.get("message", {})
            u = u.get("usage") if isinstance(u, dict) else None
            if isinstance(u, dict) and u.get("input_tokens") is not None:
                inp = _input_tokens(u, u["input_tokens"])
        elif t == "message_delta":
            u = c.get("usage")
            if isinstance(u, dict) and u.get("output_tokens") is not None:
                out = _int(u["output_tokens"])  # last one wins
    if inp is None and out is None:
        return None
    return (inp or 0, out or 0)


def extract_usage(event: Event) -> tuple[int, int] | None:
    """(input_tokens, output_tokens) for an llm event, or None when no usage
    was recorded (errored call, plain response, or a usage-less stream)."""
    if event.error is not None:
        return None
    resp = event.response
    if not isinstance(resp, dict):
        return None
    chunks = resp.get(STREAM_KEY)
    if isinstance(chunks, list):
        return _tokens_from_stream(chunks)
    # google-genai responses carry usage under `usage_metadata`, not `usage`.
    return _tokens_from_usage(resp.get("usage") or resp.get("usage_metadata"))


def account(trace: Trace, *, prices: dict[str, ModelPrice] | None = None) -> Accounting:
    """Roll a trace's llm events up into per-model token counts and estimated
    cost. `prices`, when given, is merged OVER `DEFAULT_PRICES` (override +
    extend). Non-llm events are ignored."""
    table = dict(DEFAULT_PRICES)
    if prices:
        # Normalize override keys the SAME way price_for normalizes the event
        # model (strip provider prefix / @date), so an override keyed by the
        # DISPLAYED name -- e.g. the provider-prefixed "openai/gpt-4o" that
        # `rewind stats` prints and instructs users to copy into --price -- is
        # actually applied instead of silently losing to a stale built-in.
        table.update({normalize_model(k): v for k, v in prices.items()})

    buckets: dict[str, ModelUsage] = {}
    for ev in trace.events:
        if ev.kind != "llm":
            continue
        model = extract_model(ev)
        bucket = buckets.get(model)
        if bucket is None:
            bucket = buckets[model] = ModelUsage(model=model)
        bucket.calls += 1
        usage = extract_usage(ev)
        if usage is None:
            bucket.calls_without_usage += 1
        else:
            bucket.calls_with_usage += 1
            bucket.input_tokens += usage[0]
            bucket.output_tokens += usage[1]

    acct = Accounting()
    for bucket in buckets.values():
        price = price_for(bucket.model, table)
        if price is not None:
            bucket.priced = True
            bucket.input_cost = bucket.input_tokens / 1e6 * price.input
            bucket.output_cost = bucket.output_tokens / 1e6 * price.output
        else:
            acct.unpriced_models.append(bucket.model)
        acct.total_input_tokens += bucket.input_tokens
        acct.total_output_tokens += bucket.output_tokens
        acct.total_cost += bucket.cost
        acct.calls_without_usage += bucket.calls_without_usage

    acct.per_model = sorted(
        buckets.values(),
        key=lambda m: (-m.cost, -m.total_tokens, m.model),
    )
    acct.unpriced_models.sort()
    return acct
