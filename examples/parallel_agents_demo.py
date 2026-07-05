"""rewind stress test: THREE concurrent OpenAI Agents SDK agents.

This is the hard case for record/replay:

- three unmodified `agents.Agent` instances run **concurrently** via
  `asyncio.gather`, so their LLM calls interleave nondeterministically;
- two of the tasks make the model issue **parallel tool_calls** (two
  tools in one assistant turn);
- one task is **multi-turn with a data dependency** (fetch weather,
  then feed the temperature into the calculator).

Recorded once live, then replayed offline with `match="parallel"`:
identity-based matching serves each request its recorded response no
matter how the event loop interleaves the runs this time.

The only rewind hook is `rewind.patch_openai()`.

Runs against a local content-routed stub by default ($0, no key):

    python parallel_agents_demo.py
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rewind

# ----------------------------------------------------------------------------
# Content-routed stub server. Unlike a scripted pop(0) stub, it inspects each
# request and answers deterministically -- required, because three concurrent
# agents hit it in nondeterministic order.
# ----------------------------------------------------------------------------

WEATHER = {"Paris": "18C, sunny", "Tokyo": "21C, cloudy"}
NOTES = {"dentist": "Dentist appointment on Tuesday at 3pm."}


def _tc(call_id: str, name: str, **arguments) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def route(body: dict) -> dict:
    """Pick the assistant message from the task + how many tool results exist."""
    msgs = body["messages"]
    user = next(m["content"] for m in msgs if m["role"] == "user")
    n_tools = sum(1 for m in msgs if m["role"] == "tool")

    if "Paris" in user:  # task A: parallel tool_calls (calc + weather)
        if n_tools == 0:
            return {
                "content": None,
                "tool_calls": [
                    _tc("call_a1", "calculator", expression="12*11"),
                    _tc("call_a2", "get_weather", city="Paris"),
                ],
            }
        return {"content": "12*11 = 132. Paris: 18C, sunny."}

    if "dentist" in user:  # task B: parallel tool_calls (notes + calc)
        if n_tools == 0:
            return {
                "content": None,
                "tool_calls": [
                    _tc("call_b1", "search_notes", query="dentist"),
                    _tc("call_b2", "calculator", expression="45+55"),
                ],
            }
        return {"content": "Dentist Tuesday 3pm. 45+55 = 100."}

    # task C: sequential dependency (weather -> temperature into calculator)
    if n_tools == 0:
        return {"content": None, "tool_calls": [_tc("call_c1", "get_weather", city="Tokyo")]}
    if n_tools == 1:
        return {"content": None, "tool_calls": [_tc("call_c2", "calculator", expression="21*2")]}
    return {"content": "Tokyo is 21C; doubled, that's 42."}


def make_stub_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            # Random latency, like a real API: scrambles the order in which
            # concurrent agents' calls land in the trace. Replay (instant,
            # deterministic event loop) will interleave differently -- which
            # is exactly what match="parallel" exists to absorb.
            time.sleep(random.uniform(0.0, 0.05))
            reply = route(body)
            payload = json.dumps(
                {
                    "id": "chatcmpl-stub",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "stub-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", **reply},
                            "finish_reason": (
                                "tool_calls" if reply.get("tool_calls") else "stop"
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

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ----------------------------------------------------------------------------
# The agents: stock OpenAI Agents SDK, three tools, zero rewind-specific code.
# ----------------------------------------------------------------------------

TASKS = [
    "What is 12*11, and what's the weather in Paris?",
    "Find my note about the dentist and compute 45+55.",
    "Get the weather in Tokyo, then double the temperature.",
]


def build_agent(base_url: str, model: str):
    from agents import (
        Agent,
        OpenAIChatCompletionsModel,
        function_tool,
        set_tracing_disabled,
    )
    from openai import AsyncOpenAI

    set_tracing_disabled(True)

    @function_tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression."""
        allowed = set("0123456789+-*/(). ")
        if not set(expression) <= allowed:
            raise ValueError(f"unsafe expression: {expression!r}")
        return str(eval(expression))  # noqa: S307 -- charset-restricted

    @function_tool
    def get_weather(city: str) -> str:
        """Current weather for a city."""
        return WEATHER.get(city, "unknown")

    @function_tool
    def search_notes(query: str) -> str:
        """Search the user's notes."""
        return next((v for k, v in NOTES.items() if k in query.lower()), "no match")

    client = AsyncOpenAI(
        base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "stub")
    )
    return Agent(
        name="assistant",
        instructions="Use the tools, then answer concisely.",
        model=OpenAIChatCompletionsModel(model=model, openai_client=client),
        tools=[calculator, get_weather, search_notes],
    )


def run_all(agent) -> list[str]:
    from agents import Runner

    async def gather():
        runs = [Runner.run(agent, t) for t in TASKS]
        return [r.final_output for r in await asyncio.gather(*runs)]

    return asyncio.run(gather())


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    trace = os.path.join(here, "parallel_agents_run.rewind")

    server = make_stub_server()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"

    rewind.patch_openai()  # the ONLY rewind hook
    agent = build_agent(base_url, "stub-model")

    print("== 1. record: 3 agents concurrently (7 LLM calls, interleaved) ==")
    with rewind.record(trace, meta={"framework": "openai-agents", "agents": 3}):
        live = run_all(agent)
    for out in live:
        print("   final:", out)

    tr = rewind.Trace.load(trace)
    print(f"   recorded {len(tr.events)} llm events (arrival order = luck of the loop)")

    server.shutdown()
    print('\n== 2. replay: server DOWN, match="parallel" (identity-based) ==')
    served: list[int] = []
    with rewind.replay(trace, match="parallel", on_step=lambda ev: served.append(ev.seq)):
        replayed = run_all(agent)
    for out in replayed:
        print("   final:", out)
    print(f"   served in order {served}", end="")
    print("  <- reordered vs the trace" if served != sorted(served) else "")

    assert replayed == live
    print("\nall 3 concurrent agent runs replayed identically, offline.")


if __name__ == "__main__":
    main()
