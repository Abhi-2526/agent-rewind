"""rewind against a REAL agent: the actual OpenAI SDK, real HTTP, real
tool-calling JSON.

By default this script runs against a local stub server (scripted model,
$0, no key), so it is runnable anywhere. To run against a genuine model,
point it at any OpenAI-compatible endpoint -- nothing else changes:

    # Ollama (free, local):
    BASE_URL=http://localhost:11434/v1 MODEL=llama3.2 python real_agent_demo.py

    # or any hosted endpoint:
    BASE_URL=... MODEL=... OPENAI_API_KEY=... python real_agent_demo.py

What it demonstrates:
  1. record  -- a live agent run (SDK -> HTTP -> model) captured to a trace
  2. replay  -- the same run re-executed with the server GONE: offline, $0
  3. diff    -- a second run with a different model answer, diffed step-wise

Integration pattern: the @rewind.llm wrapper returns `.model_dump()`, so
what's recorded is plain JSON -- replay hands your agent the exact same
shape it saw live. (Auto-patching the SDK captures pydantic objects via
their model_dump too, but then replay returns dicts where live code got
objects; a boundary function that normalizes to dicts avoids that split.)
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rewind

# --------------------------------------------------------------------------
# A minimal OpenAI-compatible server with a scripted "model".
# Real HTTP, real chat-completions schema, real tool_calls JSON.
# --------------------------------------------------------------------------


def make_stub_server(script: list[dict]):
    responses = list(script)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = responses.pop(0)
            payload = json.dumps(
                {
                    "id": "chatcmpl-stub",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "stub-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", **body},
                            "finish_reason": (
                                "tool_calls" if body.get("tool_calls") else "stop"
                            ),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 7,
                        "completion_tokens": 5,
                        "total_tokens": 12,
                    },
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


def tool_call(expr: str) -> dict:
    return {
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": json.dumps({"expression": expr}),
                },
            }
        ],
    }


# --------------------------------------------------------------------------
# The agent: real OpenAI client + a real tool, wrapped for rewind.
# --------------------------------------------------------------------------

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    }
]


def build_agent(base_url: str, model: str):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "stub"))

    @rewind.llm(name="openai.chat")
    def chat(**kwargs):
        # .model_dump() at the boundary: the trace stores plain JSON, and
        # replay serves your agent the same shape it saw live.
        return client.chat.completions.create(**kwargs).model_dump()

    @rewind.tool(name="calculator")
    def calculator(expression: str) -> str:
        allowed = set("0123456789+-*/(). ")
        if not set(expression) <= allowed:
            raise ValueError(f"unsafe expression: {expression!r}")
        return str(eval(expression))  # noqa: S307 -- charset-restricted

    def agent(task: str) -> str:
        messages = [{"role": "user", "content": task}]
        for _ in range(10):
            resp = chat(model=model, messages=messages, tools=TOOLS_SPEC)
            msg = resp["choices"][0]["message"]
            messages.append(msg)
            if not msg.get("tool_calls"):
                return msg["content"]
            for tc in msg["tool_calls"]:
                args = json.loads(tc["function"]["arguments"])
                result = calculator(**args)
                messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": result}
                )
        raise RuntimeError("agent did not converge")

    return agent


# --------------------------------------------------------------------------
# The demo: record live -> kill the server -> replay offline -> diff runs.
# --------------------------------------------------------------------------

def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    trace_a = os.path.join(here, "real_run.rewind")
    trace_b = os.path.join(here, "real_run_regressed.rewind")
    task = "what is 23*7+9?"

    external = "BASE_URL" in os.environ
    if external:
        base_url, model = os.environ["BASE_URL"], os.environ.get("MODEL", "llama3.2")
        server = None
    else:
        server = make_stub_server(
            [tool_call("23*7+9"), {"content": "The answer is 170."}]
        )
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        model = "stub-model"

    agent = build_agent(base_url, model)

    print("== 1. record: live agent run over real HTTP ==")
    with rewind.record(trace_a, meta={"task": task, "base_url": base_url}):
        print("   final:", agent(task))

    if server is not None:
        server.shutdown()  # the "API" no longer exists
        print("\n== 2. replay: server is DOWN; run re-executes offline ==")
    else:
        print("\n== 2. replay: offline, no request leaves this process ==")
    with rewind.replay(trace_a):
        print("   final:", agent(task))

    print("\n== 3. diff: a second run where the model answered differently ==")
    if not external:
        server2 = make_stub_server(
            [tool_call("23*7+9"), {"content": "It equals 179."}]  # regressed
        )
        agent2 = build_agent(
            f"http://127.0.0.1:{server2.server_address[1]}/v1", model
        )
        with rewind.record(trace_b, meta={"task": task}):
            agent2(task)
        server2.shutdown()
        print(rewind.render_text(rewind.diff_traces(trace_a, trace_b)))
    else:
        print("   (diff step runs in stub mode)")


if __name__ == "__main__":
    main()
