"""REAL pydantic-ai Agent (CohereModel) driven over MockTransport.

`pydantic_ai.providers.cohere.CohereProvider` constructs the real
`cohere.AsyncClientV2` client (confirmed by reading its source), so this
exercises `patch_cohere()` through a real multi-step tool-calling agent, not
just direct SDK calls.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from pydantic_ai import Agent
from pydantic_ai.models.cohere import CohereModel
from pydantic_ai.providers.cohere import CohereProvider

import rewind
from rewind.integrations import patch_cohere
import mockllm as M


def make_agent(server: M.ScriptedServer) -> Agent:
    provider = CohereProvider(
        api_key="ck-test", http_client=httpx.AsyncClient(transport=server.transport()),
    )
    model = CohereModel("command-r", provider=provider)
    agent = Agent(model, system_prompt="Answer using the weather and time tools.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"{city}: 21C, sunny."

    @agent.tool_plain
    def get_time(city: str) -> str:
        return f"{city}: 14:30."

    return agent


def script(server: M.ScriptedServer) -> None:
    server.queue_cohere(M.cohere_tool_call("get_weather", {"city": "Paris"}, call_id="call_w"))
    server.queue_cohere(M.cohere_tool_call("get_time", {"city": "Paris"}, call_id="call_t"))
    server.queue_cohere(M.cohere_message("Paris is 21C and sunny; local time 14:30."))


def run_agent(server: M.ScriptedServer) -> str:
    return make_agent(server).run_sync("Weather and time in Paris?").output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/cohere.rewind"
    unpatch = patch_cohere()
    try:
        rec = M.ScriptedServer(); script(rec)
        with rewind.record(path):
            rec_out = run_agent(rec)
        print("RECORD final:", repr(rec_out))
        print("RECORD provider calls:", len(rec.calls), rec.calls)

        rep = M.ScriptedServer(); script(rep); rep.poison()
        with rewind.replay(path):
            rep_out = run_agent(rep)
        print("REPLAY final:", repr(rep_out))
        print("REPLAY provider calls (should be 0):", len(rep.calls))

        ok = rec_out == rep_out and len(rep.calls) == 0
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
