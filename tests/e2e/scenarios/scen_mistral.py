"""REAL pydantic-ai Agent (MistralModel) driven over MockTransport.

`langchain_mistralai.ChatMistralAI` does NOT use the `mistralai` SDK at all --
it builds its own raw `httpx.Client` and calls Mistral's API directly
(confirmed by reading its `validate_environment`), so it could never exercise
`patch_mistral()`, which targets `mistralai.chat.Chat`. pydantic-ai's
`MistralProvider` does construct the real `mistralai.Mistral` client, so this
is the vehicle that actually drives `patch_mistral()` through a real
multi-step tool-calling agent.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from pydantic_ai import Agent
from pydantic_ai.models.mistral import MistralModel
from pydantic_ai.providers.mistral import MistralProvider

import rewind
from rewind.integrations import patch_mistral
import mockllm as M


def make_agent(server: M.ScriptedServer) -> Agent:
    provider = MistralProvider(
        api_key="sk-test", http_client=httpx.AsyncClient(transport=server.transport()),
    )
    model = MistralModel("mistral-small-latest", provider=provider)
    agent = Agent(model, system_prompt="Answer using the weather and time tools.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"{city}: 21C, sunny."

    @agent.tool_plain
    def get_time(city: str) -> str:
        return f"{city}: 14:30."

    return agent


def script(server: M.ScriptedServer) -> None:
    server.queue_chat(M.chat_tool_call("get_weather", {"city": "Paris"}, call_id="call_w"))
    server.queue_chat(M.chat_tool_call("get_time", {"city": "Paris"}, call_id="call_t"))
    server.queue_chat(M.chat_message("Paris is 21C and sunny; local time 14:30."))


def run_agent(server: M.ScriptedServer) -> str:
    return make_agent(server).run_sync("Weather and time in Paris?").output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mistral.rewind"
    unpatch = patch_mistral()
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
