"""Multimodal payloads through the real openai SDK over httpx.MockTransport.

The release claims 'requests/responses are opaque JSON' — the payloads that
stress that claim are image/audio parts: large base64 strings inside content
arrays (chat `image_url`, Responses `input_image`) and raw `bytes` returned by
tools. These must round-trip byte-exact, fingerprint stably (same request →
same identity on replay), and replay strictly offline.
"""

from __future__ import annotations

import base64

import pytest

import rewind

# A tiny valid PNG (1x1 transparent pixel) — realistic shape, small enough
# for a fast suite; the base64 lands inside the recorded request like a real
# vision call's would.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_DATA_URL = "data:image/png;base64," + base64.b64encode(_PNG).decode()


def _chat_body(model: str = "gpt-4o") -> dict:
    return {
        "id": "chatcmpl-mm",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "a 1x1 transparent pixel"},
        }],
        "usage": {"prompt_tokens": 900, "completion_tokens": 8, "total_tokens": 908},
    }


def test_chat_image_url_payload_replays_strictly(tmp_path):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json=_chat_body())

    client = openai.OpenAI(
        api_key="sk-test", base_url="https://mock.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "what is in this image?"},
            {"type": "image_url", "image_url": {"url": _DATA_URL}},
        ],
    }]

    unpatch = rewind.patch_openai()
    try:
        path = tmp_path / "mm.rewind"
        with rewind.record(path):
            live = client.chat.completions.create(model="gpt-4o", messages=messages)
        assert live.choices[0].message.content == "a 1x1 transparent pixel"

        # The base64 image must be in the trace verbatim (opaque JSON claim).
        raw = path.read_text()
        assert _DATA_URL in raw

        # Identical multimodal request replays STRICTLY, twice, offline.
        poison["on"] = True
        for _ in range(2):
            with rewind.replay(path):
                replayed = client.chat.completions.create(
                    model="gpt-4o", messages=messages
                )
            assert replayed.choices[0].message.content == "a 1x1 transparent pixel"
    finally:
        unpatch()


def test_responses_input_image_payload_replays_strictly(tmp_path):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("openai.resources.responses")

    poison = {"on": False}

    def handler(request):
        assert not poison["on"], "LIVE network during replay"
        return httpx.Response(200, json={
            "id": "resp_mm", "object": "response", "created_at": 0,
            "model": "gpt-4o", "status": "completed",
            "output": [{
                "id": "msg_1", "type": "message", "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "a pixel",
                             "annotations": []}],
            }],
            "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 900, "output_tokens": 3, "total_tokens": 903,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        })

    client = openai.OpenAI(
        api_key="sk-test", base_url="https://mock.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    inp = [{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "describe"},
            {"type": "input_image", "image_url": _DATA_URL, "detail": "low"},
        ],
    }]

    unpatch = rewind.patch_openai()
    try:
        path = tmp_path / "mm_resp.rewind"
        with rewind.record(path):
            live = client.responses.create(model="gpt-4o", input=inp)
        assert live.output[0].content[0].text == "a pixel"

        poison["on"] = True
        with rewind.replay(path):
            replayed = client.responses.create(model="gpt-4o", input=inp)
        assert replayed.output[0].content[0].text == "a pixel"
    finally:
        unpatch()


def test_image_bytes_tool_result_round_trips_exactly(tmp_path):
    """A tool that RETURNS raw image bytes (screenshot/render tools) must
    replay as the identical bytes object, not a marker dict or a repr."""

    @rewind.tool(name="render_chart")
    def render_chart(ticker: str) -> bytes:
        return _PNG

    path = tmp_path / "bytes.rewind"
    with rewind.record(path):
        recorded = render_chart("AAPL")
    assert recorded == _PNG

    with rewind.replay(path):
        replayed = render_chart("AAPL")
    assert isinstance(replayed, bytes)
    assert replayed == _PNG  # byte-exact, including non-UTF8 PNG header
