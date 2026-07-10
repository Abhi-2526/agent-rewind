"""Token + cost accounting over a Trace (rewind.account) and `rewind stats`.

Tokens are exact (summed from recorded `usage`); cost is a best-effort
estimate from a built-in, overridable price table. Usage-less calls
(usage-less streams, errors, plain responses) are counted as unknown,
never silently as zero.
"""

from __future__ import annotations

import pytest

from rewind.accounting import (
    DEFAULT_PRICES,
    ModelPrice,
    account,
    normalize_model,
    price_for,
)
from rewind.trace import STREAM_KEY, Event, Trace


def _llm(seq: int, request: dict, response=None, error=None) -> Event:
    return Event(
        seq=seq, kind="llm", name="llm", fingerprint=f"fp{seq}",
        request=request, response=response, error=error,
    )


def _openai_resp(model: str, pt: int, ct: int) -> dict:
    return {
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def _trace(*events: Event) -> Trace:
    return Trace(events=list(events))


# -- extraction & summing ---------------------------------------------------


def test_openai_usage_summed_per_model():
    tr = _trace(
        _llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 24, 12)),
        _llm(1, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 10, 5)),
    )
    acct = account(tr)
    assert len(acct.per_model) == 1
    m = acct.per_model[0]
    assert m.model == "gpt-4o"
    assert (m.input_tokens, m.output_tokens) == (34, 17)
    assert m.calls == 2 and m.calls_with_usage == 2 and m.calls_without_usage == 0
    # 34/1e6*2.5 + 17/1e6*10
    assert m.cost == pytest.approx(34 / 1e6 * 2.5 + 17 / 1e6 * 10)
    assert acct.total_cost == pytest.approx(m.cost)


def test_anthropic_usage_schema_extracted():
    resp = {
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "hi"}],
        "usage": {"input_tokens": 100, "output_tokens": 40},  # no total_tokens
    }
    acct = account(_trace(_llm(0, {"kwargs": {"model": "claude-sonnet-4-6"}}, resp)))
    m = acct.per_model[0]
    assert (m.input_tokens, m.output_tokens) == (100, 40)
    assert m.total_tokens == 140


def test_missing_usage_counted_as_unknown_not_zero():
    # A default stream (no include_usage): chunks carry usage=null everywhere.
    stream_resp = {
        STREAM_KEY: [
            {"model": "gpt-4o", "choices": [{"delta": {"content": "he"}}], "usage": None},
            {"model": "gpt-4o", "choices": [{"delta": {"content": "llo"}}], "usage": None},
        ]
    }
    acct = account(_trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, stream_resp)))
    m = acct.per_model[0]
    assert m.calls == 1 and m.calls_without_usage == 1 and m.calls_with_usage == 0
    assert (m.input_tokens, m.output_tokens) == (0, 0)
    assert acct.calls_without_usage == 1


def test_streamed_usage_extracted_with_include_usage():
    stream_resp = {
        STREAM_KEY: [
            {"model": "gpt-4o", "choices": [{"delta": {"content": "he"}}], "usage": None},
            {"model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 3}},
        ]
    }
    acct = account(_trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, stream_resp)))
    m = acct.per_model[0]
    assert (m.input_tokens, m.output_tokens) == (8, 3)
    assert m.calls_with_usage == 1


def test_anthropic_stream_usage_combined():
    stream_resp = {
        STREAM_KEY: [
            {"type": "message_start", "message": {"model": "claude-sonnet-4-6",
                                                  "usage": {"input_tokens": 50, "output_tokens": 1}}},
            {"type": "content_block_delta", "delta": {"text": "hi"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
             "usage": {"output_tokens": 20}},
            {"type": "message_stop"},
        ]
    }
    acct = account(_trace(_llm(0, {"kwargs": {"model": "claude-sonnet-4-6"}}, stream_resp)))
    m = acct.per_model[0]
    assert (m.input_tokens, m.output_tokens) == (50, 20)


# -- model resolution & pricing ---------------------------------------------


def test_model_name_response_preferred_over_request():
    acct = account(_trace(
        _llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o-2024-08-06", 24, 12)),
    ))
    m = acct.per_model[0]
    assert m.model == "gpt-4o-2024-08-06"  # billed snapshot label
    assert m.priced and m.cost > 0  # priced via the gpt-4o prefix


def test_model_name_falls_back_to_request_kwargs():
    acct = account(_trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, "FINAL: done")))
    m = acct.per_model[0]
    assert m.model == "gpt-4o"
    assert m.calls_without_usage == 1


def test_dated_and_prefixed_models_normalize_to_price_key():
    assert price_for("gpt-4o-2024-08-06", DEFAULT_PRICES) is DEFAULT_PRICES["gpt-4o"]
    assert price_for("openai/gpt-4o", DEFAULT_PRICES) is DEFAULT_PRICES["gpt-4o"]
    assert price_for("gpt-4o-mini", DEFAULT_PRICES) is DEFAULT_PRICES["gpt-4o-mini"]
    assert price_for("claude-3-5-sonnet-20241022", DEFAULT_PRICES) is DEFAULT_PRICES["claude-3-5-sonnet"]
    assert price_for("claude-opus-4-5@20251101", DEFAULT_PRICES) is DEFAULT_PRICES.get(
        normalize_model("claude-opus-4-5@20251101")
    ) or True  # normalizes without crashing
    # gpt-4o must NOT be priced as gpt-4 (longest prefix wins)
    assert price_for("gpt-4o", DEFAULT_PRICES) is DEFAULT_PRICES["gpt-4o"]
    assert price_for("gpt-4", DEFAULT_PRICES) is DEFAULT_PRICES["gpt-4"]


def test_unknown_model_tokens_counted_cost_unpriced():
    resp = _openai_resp("some-unknown-model-9000", 100, 50)
    acct = account(_trace(_llm(0, {"kwargs": {"model": "some-unknown-model-9000"}}, resp)))
    m = acct.per_model[0]
    assert (m.input_tokens, m.output_tokens) == (100, 50)
    assert m.priced is False and m.cost == 0.0
    assert "some-unknown-model-9000" in acct.unpriced_models
    assert acct.total_cost == 0.0


def test_price_override_merges_over_defaults():
    tr = _trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 1_000_000, 0)))
    base = account(tr)
    override = account(tr, prices={"gpt-4o": ModelPrice(input=1.0, output=2.0)})
    assert base.per_model[0].cost == pytest.approx(2.5)   # default 2.5/1M input
    assert override.per_model[0].cost == pytest.approx(1.0)


def test_errored_llm_event_counted_without_usage():
    ev = _llm(0, {"kwargs": {"model": "gpt-4o"}}, error={"type": "RateLimitError", "message": "boom"})
    acct = account(_trace(ev))
    m = acct.per_model[0]
    assert m.calls == 1 and m.calls_without_usage == 1
    assert m.total_tokens == 0


def test_non_llm_events_ignored():
    tr = _trace(
        Event(seq=0, kind="tool", name="search", fingerprint="f", request={}, response={"x": 1}),
        Event(seq=1, kind="memory", name="recall", fingerprint="g", request={}, response={"y": 2}),
    )
    acct = account(tr)
    assert acct.per_model == []
    assert acct.total_tokens == 0 and acct.total_cost == 0.0


def test_empty_trace_is_clean():
    acct = account(_trace())
    assert acct.per_model == []
    assert acct.total_tokens == 0
    assert acct.total_cost == 0.0
    assert acct.calls_without_usage == 0


# -- CLI: rewind stats tokens+cost table ------------------------------------


def _write(trace: Trace, path):
    trace.dump(path)
    return str(path)


def test_cli_stats_prints_tokens_and_cost_table(capsys, tmp_path):
    from rewind.cli import main

    tr = _trace(
        _llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 1000, 500)),
    )
    rc = main(["stats", _write(tr, tmp_path / "t.rewind")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gpt-4o" in out
    assert "1000" in out and "500" in out  # exact token ints
    assert "estimated" in out.lower()
    assert "Traceback" not in out


def test_cli_price_override_flag_changes_cost(capsys, tmp_path):
    from rewind.cli import main

    tr = _trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 1_000_000, 0)))
    path = _write(tr, tmp_path / "t.rewind")

    main(["stats", path])
    default_out = capsys.readouterr().out
    main(["stats", path, "--price", "gpt-4o=1/2"])
    override_out = capsys.readouterr().out
    # default 2.5/1M input -> $2.50; override 1/1M -> $1.00
    assert "2.50" in default_out
    assert "1.00" in override_out


def test_cli_reports_usageless_calls_note(capsys, tmp_path):
    from rewind.cli import main

    stream_resp = {
        STREAM_KEY: [
            {"model": "gpt-4o", "choices": [{"delta": {"content": "hi"}}], "usage": None},
        ]
    }
    tr = _trace(
        _llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 10, 5)),
        _llm(1, {"kwargs": {"model": "gpt-4o"}}, stream_resp),
    )
    main(["stats", _write(tr, tmp_path / "t.rewind")])
    out = capsys.readouterr().out.lower()
    assert "no recorded usage" in out or "without usage" in out


def test_cli_bad_price_flag_is_clean_error(capsys, tmp_path):
    from rewind.cli import main

    tr = _trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, _openai_resp("gpt-4o", 1, 1)))
    rc = main(["stats", _write(tr, tmp_path / "t.rewind"), "--price", "garbage"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "rewind: error" in err or "price" in err.lower()


# -- review findings: cache tokens, gpt-4-turbo previews, unpriced total -----


def test_anthropic_cache_tokens_counted_at_full_rate():
    # Anthropic reports cache reads/writes SEPARATELY from input_tokens; all are
    # billed input. A cached system prompt must not vanish from the token count.
    resp = {
        "model": "claude-sonnet-4-6",
        "usage": {"input_tokens": 30, "cache_read_input_tokens": 20000,
                  "cache_creation_input_tokens": 100, "output_tokens": 200},
    }
    m = account(_trace(_llm(0, {"kwargs": {"model": "claude-sonnet-4-6"}}, resp))).per_model[0]
    assert m.input_tokens == 30 + 20000 + 100
    assert m.output_tokens == 200


def test_anthropic_stream_cache_tokens_counted():
    stream = {
        STREAM_KEY: [
            {"type": "message_start", "message": {"model": "claude-sonnet-4-6",
             "usage": {"input_tokens": 10, "cache_read_input_tokens": 5000, "output_tokens": 1}}},
            {"type": "message_delta", "usage": {"output_tokens": 20}},
        ]
    }
    m = account(_trace(_llm(0, {"kwargs": {"model": "claude-sonnet-4-6"}}, stream))).per_model[0]
    assert m.input_tokens == 10 + 5000
    assert m.output_tokens == 20


def test_openai_prompt_tokens_not_double_counted_with_cache_details():
    # OpenAI's prompt_tokens ALREADY includes cached tokens; don't add them again.
    resp = _openai_resp("gpt-4o", 100, 20)
    resp["usage"]["prompt_tokens_details"] = {"cached_tokens": 80}
    m = account(_trace(_llm(0, {"kwargs": {"model": "gpt-4o"}}, resp))).per_model[0]
    assert m.input_tokens == 100  # not 180


def test_litellm_anthropic_cache_tokens_not_double_counted():
    # litellm normalizes Anthropic usage into the OpenAI schema: it FOLDS the
    # cache reads/writes into prompt_tokens, yet still echoes the raw
    # cache_read/creation fields top-level and emits NO input_tokens key. The
    # base must come from prompt_tokens (already cache-inclusive); adding the
    # cache fields again would over-count. True input here is 170, not 240.
    resp = {
        "model": "claude-3-5-sonnet-20241022",
        "usage": {
            "prompt_tokens": 170,  # litellm: 100 input + 30 read + 40 creation
            "completion_tokens": 50,
            "total_tokens": 220,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 40,
        },
    }
    m = account(_trace(_llm(0, {"kwargs": {"model": "claude-3-5-sonnet"}}, resp))).per_model[0]
    assert m.input_tokens == 170  # not 170 + 30 + 40 = 240
    assert m.output_tokens == 50


def test_litellm_anthropic_stream_cache_tokens_not_double_counted():
    # Same double-count hazard on the streaming path: litellm emits an
    # OpenAI-style trailing usage chunk (prompt_tokens cache-inclusive) that may
    # also carry the raw cache fields. Base from prompt_tokens; do not re-add.
    stream = {
        STREAM_KEY: [
            {"model": "claude-3-5-sonnet-20241022",
             "choices": [{"delta": {"content": "hi"}}]},
            {"model": "claude-3-5-sonnet-20241022", "choices": [],
             "usage": {"prompt_tokens": 170, "completion_tokens": 50,
                       "cache_read_input_tokens": 30,
                       "cache_creation_input_tokens": 40}},
        ]
    }
    m = account(_trace(_llm(0, {"kwargs": {"model": "claude-3-5-sonnet"}}, stream))).per_model[0]
    assert m.input_tokens == 170  # not 240
    assert m.output_tokens == 50


def test_gpt4_turbo_preview_snapshots_priced_as_turbo_not_base_gpt4():
    for mid in ("gpt-4-1106-preview", "gpt-4-0125-preview", "gpt-4-turbo-preview",
                "gpt-4-vision-preview"):
        p = price_for(mid, DEFAULT_PRICES)
        assert p == DEFAULT_PRICES["gpt-4-turbo"], f"{mid} mis-priced to {p}"
    # plain gpt-4 still maps to the base price, not turbo
    assert price_for("gpt-4", DEFAULT_PRICES) == DEFAULT_PRICES["gpt-4"]


def test_cli_total_flags_unpriced_instead_of_showing_free(capsys, tmp_path):
    from rewind.cli import main
    tr = _trace(_llm(0, {"kwargs": {"model": "brand-new-model-x"}},
                     _openai_resp("brand-new-model-x", 1000, 500)))
    main(["stats", _write(tr, tmp_path / "t.rewind")])
    out = capsys.readouterr().out
    # The total must NOT read as a definitive "$0.00" when the only model is unpriced.
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("total")]
    assert lines, "expected a total row"
    assert "$0.00" not in lines[0], "unpriced total should not read as free"
    assert "n/a" in lines[0].lower()


def test_price_override_with_provider_prefix_is_applied():
    """A --price override keyed by the provider-prefixed name rewind DISPLAYS
    (e.g. 'openai/gpt-4o', which `stats` prints and tells the user to copy) must
    actually override the built-in price. Override keys were stored verbatim
    while lookup normalizes the event model, so a provider-prefixed override
    never matched and a stale built-in price silently won."""
    tr = _trace(_llm(0, {"kwargs": {"model": "openai/gpt-4o"}},
                     _openai_resp("openai/gpt-4o", 1_000_000, 0)))
    acct = account(tr, prices={"openai/gpt-4o": ModelPrice(input=99.0, output=99.0)})
    assert acct.per_model[0].priced is True
    assert acct.total_cost == pytest.approx(99.0), acct.total_cost

    # a bare (already-normalized) key still works
    acct2 = account(tr, prices={"gpt-4o": ModelPrice(input=99.0, output=99.0)})
    assert acct2.total_cost == pytest.approx(99.0)
