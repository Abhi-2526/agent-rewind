"""rewind with an UNMODIFIED OpenAI Agents SDK agent (fully async).

`agents.Runner` drives an async agent loop over `AsyncOpenAI` -- this
exercises rewind's async auto-patching against a production framework.
The only rewind hook is `rewind.patch_openai()`.

Runs against a local stub by default ($0, no key):

    python openai_agents_demo.py

or against any OpenAI-compatible endpoint:

    BASE_URL=http://localhost:11434/v1 MODEL=llama3.2 python openai_agents_demo.py
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rewind

# ----------------------------------------------------------------------------
# Stub server (chat-completions wire format with tool_calls).
# ----------------------------------------------------------------------------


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

        def log_message(self, *a):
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


# ----------------------------------------------------------------------------
# The agent: stock OpenAI Agents SDK, zero rewind-specific code.
# ----------------------------------------------------------------------------


def build_agent(base_url: str, model: str):
    from agents import (
        Agent,
        OpenAIChatCompletionsModel,
        function_tool,
        set_tracing_disabled,
    )
    from openai import AsyncOpenAI

    set_tracing_disabled(True)  # no telemetry uploads from the demo

    @function_tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression."""
        allowed = set("0123456789+-*/(). ")
        if not set(expression) <= allowed:
            raise ValueError(f"unsafe expression: {expression!r}")
        return str(eval(expression))  # noqa: S307 -- charset-restricted

    client = AsyncOpenAI(
        base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "stub")
    )
    return Agent(
        name="calc-agent",
        instructions="Use the calculator tool, then answer.",
        model=OpenAIChatCompletionsModel(model=model, openai_client=client),
        tools=[calculator],
    )


def run(agent, task: str) -> str:
    from agents import Runner

    return asyncio.run(Runner.run(agent, task)).final_output


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    trace = os.path.join(here, "openai_agents_run.rewind")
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

    rewind.patch_openai()  # the ONLY rewind hook
    agent = build_agent(base_url, model)

    print("== 1. record: live OpenAI Agents SDK run (async) ==")
    with rewind.record(trace, meta={"framework": "openai-agents", "task": task}):
        live = run(agent, task)
    print("   final:", live)

    if server is not None:
        server.shutdown()
        print("\n== 2. replay: server is DOWN; same run, offline ==")
    else:
        print("\n== 2. replay: offline ==")
    with rewind.replay(trace):
        replayed = run(agent, task)
    print("   final:", replayed)

    assert replayed == live
    print("\nlive and replayed runs are identical.")


if __name__ == "__main__":
    main()
