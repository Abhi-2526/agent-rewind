"""rewind with the REAL AsyncOpenAI client, streaming over real HTTP (SSE).

Zero code changes to the "agent": `rewind.patch_openai()` intercepts the
SDK itself, sync and async. Streaming is recorded as its chunk sequence;
replay serves the same chunks back as a fake stream of real
`ChatCompletionChunk` objects -- with the server gone.

Runs against a local stub by default ($0, no key). Point it at any
OpenAI-compatible endpoint instead:

    BASE_URL=http://localhost:11434/v1 MODEL=llama3.2 python async_streaming_demo.py
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rewind

# --------------------------------------------------------------------------
# Stub server: real chat-completions schema, including SSE streaming.
# --------------------------------------------------------------------------


def make_stub_server(text: str):
    words = text.split(" ")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                deltas = [w + " " for w in words[:-1]] + [words[-1]]
                for i, piece in enumerate(deltas):
                    chunk = {
                        "id": "chatcmpl-stub",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "stub-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece}
                                | ({"role": "assistant"} if i == 0 else {}),
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                done = {
                    "id": "chatcmpl-stub",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "stub-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                payload = json.dumps(
                    {
                        "id": "chatcmpl-stub",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "stub-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *a):  # quiet
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --------------------------------------------------------------------------
# The "agent": an unmodified async streaming consumer.
# --------------------------------------------------------------------------


async def stream_answer(client, model: str, task: str) -> str:
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": task}],
        stream=True,
    )
    pieces = []
    async for chunk in stream:  # real ChatCompletionChunk objects, both ways
        delta = chunk.choices[0].delta.content
        if delta:
            pieces.append(delta)
            print(delta, end="", flush=True)
    print()
    return "".join(pieces)


def main() -> None:
    from openai import AsyncOpenAI

    here = os.path.dirname(os.path.abspath(__file__))
    trace = os.path.join(here, "async_stream.rewind")
    task = "say something reassuring about determinism"

    external = "BASE_URL" in os.environ
    if external:
        base_url, model = os.environ["BASE_URL"], os.environ.get("MODEL", "llama3.2")
        server = None
    else:
        server = make_stub_server("Determinism means never having to say maybe.")
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        model = "stub-model"

    client = AsyncOpenAI(
        base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "stub")
    )
    rewind.patch_openai()  # the ONLY rewind hook: no agent changes

    print("== 1. record: async client, streaming over real HTTP ==")
    with rewind.record(trace, meta={"task": task}):
        live = asyncio.run(stream_answer(client, model, task))

    if server is not None:
        server.shutdown()
        print("\n== 2. replay: server is DOWN; same stream, offline ==")
    else:
        print("\n== 2. replay: offline, no request leaves this process ==")
    with rewind.replay(trace):
        replayed = asyncio.run(stream_answer(client, model, task))

    assert replayed == live, "replayed stream must equal the live one"
    print("\nlive and replayed streams are identical.")


if __name__ == "__main__":
    main()
