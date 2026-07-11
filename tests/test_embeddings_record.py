"""Embeddings recording/replay: openai + litellm, real SDKs over MockTransport.

Embedding calls are the retrieval half of most agents and were previously
unrecorded — during replay they went LIVE. These tests pin the contract:
record once, poison the transport, replay returns the real typed SDK object
(vectors + usage intact) with zero network calls. Records under kind="llm"
so token/cost accounting counts them (input tokens; output 0).
"""

from __future__ import annotations

import base64

import pytest

import rewind

EMBED_BODY = {
    "object": "list",
    "data": [
        {"object": "embedding", "index": 0, "embedding": [0.1, -0.2, 0.3]},
        {"object": "embedding", "index": 1, "embedding": [0.5, 0.0, -0.5]},
    ],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 8, "total_tokens": 8},
}


def _b64_body() -> dict:
    """The wire shape the SDK actually requests by default: when the caller
    omits encoding_format, openai-python injects encoding_format='base64' and
    post-parses the base64 float32 buffers back to float lists."""
    import array
    import copy

    body = copy.deepcopy(EMBED_BODY)
    for item in body["data"]:
        raw = array.array("f", item["embedding"]).tobytes()
        item["embedding"] = base64.b64encode(raw).decode()
    return body


def _client(handler):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    return openai.OpenAI(
        api_key="sk-test", base_url="https://mock.test/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _approx_vectors(resp):
    return [[round(x, 4) for x in d.embedding] for d in resp.data]


def test_openai_embeddings_record_then_replay_offline(trace_path):
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from openai.types import CreateEmbeddingResponse

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        assert request.url.path.endswith("/embeddings")
        return httpx.Response(200, json=EMBED_BODY)

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="text-embedding-3-small",
                input=["hello", "world"],
                encoding_format="float",
            )
        assert isinstance(live, CreateEmbeddingResponse)
        assert live.usage.prompt_tokens == 8

        trace = rewind.Trace.load(trace_path)
        assert len(trace) == 1
        assert trace.events[0].name == "openai.embeddings.create"
        assert trace.events[0].kind == "llm"  # counted by accounting

        poison["on"] = True
        with rewind.replay(trace_path, require_full_consumption=True):
            replayed = client.embeddings.create(
                model="text-embedding-3-small",
                input=["hello", "world"],
                encoding_format="float",
            )
        assert isinstance(replayed, CreateEmbeddingResponse)  # revived typed
        assert _approx_vectors(replayed) == _approx_vectors(live)
        assert replayed.usage.prompt_tokens == 8
        assert replayed.model == live.model
    finally:
        unpatch()


def test_openai_embeddings_async_replay_offline(trace_path):
    import asyncio

    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from openai.types import CreateEmbeddingResponse

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=EMBED_BODY)

    client = openai.AsyncOpenAI(
        api_key="sk-test", base_url="https://mock.test/v1", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            live = asyncio.run(client.embeddings.create(
                model="text-embedding-3-small", input=["hi"],
                encoding_format="float",
            ))
        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = asyncio.run(client.embeddings.create(
                model="text-embedding-3-small", input=["hi"],
                encoding_format="float",
            ))
        assert isinstance(replayed, CreateEmbeddingResponse)
        assert _approx_vectors(replayed) == _approx_vectors(live)
    finally:
        unpatch()


def test_openai_embeddings_default_base64_records_parsed_floats(trace_path):
    """Callers usually omit encoding_format; the SDK requests base64 and
    post-parses to floats. The trace must hold the PARSED float lists (what
    the agent saw), and the identical call must replay strictly — proving the
    SDK-injected encoding_format never leaks into the recorded identity."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=_b64_body())

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="text-embedding-3-small", input=["hello", "world"]
            )
        assert isinstance(live.data[0].embedding[0], float)  # SDK post-parsed

        ev = rewind.Trace.load(trace_path).events[0]
        first = ev.response["data"][0]["embedding"]
        assert isinstance(first, list) and isinstance(first[0], float), (
            "trace must hold parsed floats, not the base64 wire form"
        )

        poison["on"] = True
        with rewind.replay(trace_path):  # strict: same user kwargs, no leak
            replayed = client.embeddings.create(
                model="text-embedding-3-small", input=["hello", "world"]
            )
        assert _approx_vectors(replayed) == _approx_vectors(live)
    finally:
        unpatch()


def test_openai_embeddings_raw_response_path(trace_path):
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=EMBED_BODY)

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            raw = client.with_raw_response.embeddings.create(
                model="text-embedding-3-small", input=["hi"],
                encoding_format="float",
            )
        live = raw.parse()
        assert live.usage.prompt_tokens == 8

        poison["on"] = True
        with rewind.replay(trace_path):
            shim = client.with_raw_response.embeddings.create(
                model="text-embedding-3-small", input=["hi"],
                encoding_format="float",
            )
        replayed = shim.parse()
        assert _approx_vectors(replayed) == _approx_vectors(live)
    finally:
        unpatch()


def test_litellm_embedding_record_then_replay_offline(trace_path):
    litellm = pytest.importorskip("litellm")
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=EMBED_BODY)

    inner = openai.OpenAI(
        api_key="sk-test", base_url="https://mock.test/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    unpatch = rewind.patch_litellm()
    unpatch_openai = rewind.patch_openai()  # nested-provider dedupe must hold
    try:
        with rewind.record(trace_path):
            live = litellm.embedding(
                model="openai/text-embedding-3-small", input=["hello", "world"],
                client=inner,
            )
        trace = rewind.Trace.load(trace_path)
        assert len(trace) == 1, "litellm->openai must record ONE event, not two"
        assert trace.events[0].name == "litellm.embedding"

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = litellm.embedding(
                model="openai/text-embedding-3-small", input=["hello", "world"],
                client=inner,
            )
        assert isinstance(replayed, litellm.EmbeddingResponse)  # revived typed
        assert replayed.usage.prompt_tokens == live.usage.prompt_tokens
        assert [d["embedding"] if isinstance(d, dict) else d.embedding
                for d in replayed.data] == [
            d["embedding"] if isinstance(d, dict) else d.embedding
            for d in live.data
        ]
    finally:
        unpatch_openai()
        unpatch()


def test_embedding_usage_is_counted_and_priced(trace_path):
    """Embedding usage has prompt_tokens but no completion_tokens: accounting
    must count input, report output 0, and price the known embed models."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    def handler(request):
        return httpx.Response(200, json=EMBED_BODY)

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            client.embeddings.create(
                model="text-embedding-3-small", input=["hello", "world"],
                encoding_format="float",
            )
    finally:
        unpatch()

    acct = rewind.account(rewind.Trace.load(trace_path))
    m = acct.per_model[0]
    assert m.model == "text-embedding-3-small"
    assert (m.input_tokens, m.output_tokens) == (8, 0)
    assert m.calls_without_usage == 0
    assert m.priced, "known embedding models must be priced (input-only)"
    assert m.cost == pytest.approx(8 / 1e6 * 0.02)


def test_openai_embeddings_dimensions_param_replays_strictly(trace_path):
    """`dimensions=` (Matryoshka/truncated embeddings, text-embedding-3-*) is
    just another kwarg to the ladder -- it flows into the fingerprint like
    any other, so a strict replay must still match. This pins that a
    provider-specific parameter doesn't need special-casing in the surface."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}
    seen_dims = []

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        import json

        seen_dims.append(json.loads(request.content).get("dimensions"))
        body = {**EMBED_BODY, "data": [
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
        ]}
        return httpx.Response(200, json=body)

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with rewind.record(trace_path):
            live = client.embeddings.create(
                model="text-embedding-3-small", input="hi", dimensions=2,
                encoding_format="float",
            )
        assert seen_dims == [2]

        poison["on"] = True
        with rewind.replay(trace_path):
            replayed = client.embeddings.create(
                model="text-embedding-3-small", input="hi", dimensions=2,
                encoding_format="float",
            )
        assert _approx_vectors(replayed) == _approx_vectors(live)

        # A DIFFERENT dimensions value is a genuinely different call --
        # strict matching must refuse to serve it from this recording.
        with pytest.raises(rewind.DivergenceError):
            with rewind.replay(trace_path):
                client.embeddings.create(
                    model="text-embedding-3-small", input="hi", dimensions=99,
                    encoding_format="float",
                )
    finally:
        unpatch()


def test_openai_embeddings_error_replays_as_original_class(trace_path):
    """Embeddings calls use the SAME non-streaming error path as chat
    completions -- a rate-limit/invalid-input error must replay catchable as
    the original provider class, exactly like every other non-stream llm
    surface (see test_error_recovery.py). Not stream-specific, but previously
    unverified for this particular surface."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    import openai

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(
            429,
            json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
        )

    client = _client(handler)
    unpatch = rewind.patch_openai()
    try:
        with pytest.raises(openai.RateLimitError):
            with rewind.record(trace_path):
                client.embeddings.create(model="text-embedding-3-small", input="hi")

        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.error is not None
        assert ev.error["qualname"] == "RateLimitError"

        poison["on"] = True
        with rewind.replay(trace_path):
            with pytest.raises(openai.RateLimitError) as ei:
                client.embeddings.create(model="text-embedding-3-small", input="hi")
        assert isinstance(ei.value, rewind.ReplayedError)
        assert ei.value.status_code == 429
    finally:
        unpatch()
