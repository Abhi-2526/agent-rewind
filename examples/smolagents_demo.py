"""rewind + smolagents: record/replay a REAL agent framework, zero changes.

smolagents (Hugging Face) routes LiteLLMModel calls through
`litellm.completion`. `rewind.patch_litellm()` intercepts exactly that,
so an unmodified smolagents agent is recorded and replayed -- the
framework never knows.

Default: a local stub server speaks the OpenAI wire format ($0, no key,
runs anywhere). With Ollama installed, run the SAME agent against a real
model:

    ollama pull llama3.2
    USE_OLLAMA=1 python smolagents_demo.py            # record live
    USE_OLLAMA=1 REPLAY=1 python smolagents_demo.py   # stop ollama first:
                                                      # replays offline

What this proves:
  * auto-patching captures third-party framework internals
  * type revival: replay serves litellm a real ModelResponse, so
    smolagents' `resp.choices[0].message` works identically offline
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rewind

# --------------------------------------------------------------------------
# Stub OpenAI-compatible server (skipped when USE_OLLAMA=1)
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
                        "prompt_tokens": 9,
                        "completion_tokens": 5,
                        "total_tokens": 14,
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


def _tc(name: str, args: dict, call_id: str) -> dict:
    return {
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


# --------------------------------------------------------------------------
# The agent: 100% smolagents. rewind never appears below this line except
# for the record/replay context managers and one patch_litellm() call.
# --------------------------------------------------------------------------


def build_agent(model_id: str, api_base: str | None, api_key: str | None):
    from smolagents import LiteLLMModel, ToolCallingAgent, tool

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression.

        Args:
            expression: An arithmetic expression like "23*7+9".
        """
        allowed = set("0123456789+-*/(). ")
        if not set(expression) <= allowed:
            raise ValueError(f"unsafe expression: {expression!r}")
        return str(eval(expression))  # noqa: S307 -- charset-restricted

    model = LiteLLMModel(model_id=model_id, api_base=api_base, api_key=api_key)
    return ToolCallingAgent(tools=[calculator], model=model, max_steps=4)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    trace = os.path.join(here, "smolagents_run.rewind")
    task = "What is 23*7+9? Use the calculator."

    use_ollama = os.environ.get("USE_OLLAMA") == "1"
    replay_only = os.environ.get("REPLAY") == "1"

    if use_ollama:
        model_id = "ollama_chat/" + os.environ.get("MODEL", "llama3.2")
        api_base, api_key = None, None
        server = None
    else:
        server = make_stub_server(
            [
                _tc("calculator", {"expression": "23*7+9"}, "call_1"),
                _tc("final_answer", {"answer": "23*7+9 = 170"}, "call_2"),
            ]
        )
        model_id = "openai/stub-model"
        api_base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        api_key = "stub"

    unpatch = rewind.patch_litellm()  # the ONLY hook into the framework
    try:
        agent = build_agent(model_id, api_base, api_key)

        if not replay_only:
            print("== record: live smolagents run ==")
            with rewind.record(trace, meta={"framework": "smolagents", "task": task}):
                print("   answer:", agent.run(task))
            if server is not None:
                server.shutdown()
                print("\n== replay: stub server is DOWN ==")
            else:
                return  # ollama record done; run again with REPLAY=1

        agent2 = build_agent(model_id, api_base, api_key)  # fresh agent
        with rewind.replay(trace):
            print("   answer:", agent2.run(task))
        print("\nreplayed offline: same answer, $0, no model running.")
    finally:
        unpatch()


if __name__ == "__main__":
    main()
