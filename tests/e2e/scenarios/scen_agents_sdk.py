"""REAL OpenAI Agents SDK (openai-agents 0.18) multi-turn tool agent driven over
MockTransport (Responses API). Validates rewind's fresh responses patch through
an actual agent framework: record -> replay-offline-poisoned -> assert identical
final output + zero network.
"""
from __future__ import annotations

import sys
import warnings

warnings.simplefilter("ignore")

import httpx
from openai import AsyncOpenAI

import agents
from agents import Agent, Runner, function_tool

import rewind
from rewind.integrations import patch_openai
import mockllm as M


# -- the agent's tools (real @function_tool) --------------------------------
@function_tool
def get_weather(city: str) -> str:
    return f"The weather in {city} is 21C and sunny."


@function_tool
def get_time(city: str) -> str:
    return f"The local time in {city} is 14:30."


def build_agent():
    return Agent(
        name="Concierge",
        instructions="You help with weather and time. Use tools, then answer.",
        tools=[get_weather, get_time],
        model="gpt-4o",
    )


def make_client(server: M.ScriptedServer) -> AsyncOpenAI:
    return AsyncOpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                       http_client=httpx.AsyncClient(transport=server.transport()))


def script(server: M.ScriptedServer) -> None:
    """A 3-turn ReAct run: weather tool -> time tool -> final answer."""
    server.queue_response(M.resp_function_call("get_weather", {"city": "Paris"}, call_id="c1"))
    server.queue_response(M.resp_function_call("get_time", {"city": "Paris"}, call_id="c2"))
    server.queue_response(M.resp_message("It's 21C and sunny in Paris, local time 14:30."))


def run_agent(server: M.ScriptedServer) -> str:
    agents.set_default_openai_client(make_client(server), use_for_tracing=False)
    agents.set_default_openai_api("responses")
    agents.set_tracing_disabled(True)
    result = Runner.run_sync(build_agent(), "What's the weather and time in Paris?")
    return result.final_output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agents_sdk.rewind"
    unpatch = patch_openai()
    try:
        # RECORD (live against MockTransport)
        rec_server = M.ScriptedServer(); script(rec_server)
        with rewind.record(path):
            rec_out = run_agent(rec_server)
        print("RECORD final_output:", repr(rec_out))
        print("RECORD provider calls:", len(rec_server.calls), rec_server.calls)

        # REPLAY (poisoned: any socket raises). Re-arm the script so if rewind
        # WRONGLY goes live we'd serve wrong data; poison guarantees it can't.
        rep_server = M.ScriptedServer(); script(rep_server); rep_server.poison()
        with rewind.replay(path):
            rep_out = run_agent(rep_server)
        print("REPLAY final_output:", repr(rep_out))
        print("REPLAY provider calls (should be 0):", len(rep_server.calls))

        ok = (rec_out == rep_out) and (len(rep_server.calls) == 0)
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
