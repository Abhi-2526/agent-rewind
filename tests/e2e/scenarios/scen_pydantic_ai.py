"""REAL pydantic-ai Agent (2.8) over MockTransport, exercising its distinctive
ModelRetry flow: the tool rejects a bad city, the model re-prompts, then
succeeds. 3 chat.completions turns. Tests rewind against pydantic-ai's shapes.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import rewind
from rewind.integrations import patch_openai
import mockllm as M


def make_agent(server: M.ScriptedServer) -> Agent:
    client = AsyncOpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                         http_client=httpx.AsyncClient(transport=server.transport()))
    model = OpenAIChatModel("gpt-4o", provider=OpenAIProvider(openai_client=client))
    agent = Agent(model, system_prompt="Answer using the weather tool.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        if city != "Paris":
            raise ModelRetry(f"Unknown city {city!r}; did you mean 'Paris'?")
        return f"{city}: 21C, sunny."

    return agent


def script(server: M.ScriptedServer) -> None:
    # 1) bad city -> tool raises ModelRetry
    server.queue_chat(M.chat_tool_call("get_weather", {"city": "Pris"}, call_id="c1"))
    # 2) corrected city -> tool succeeds
    server.queue_chat(M.chat_tool_call("get_weather", {"city": "Paris"}, call_id="c2"))
    # 3) final answer
    server.queue_chat(M.chat_message("The weather in Paris is 21C and sunny."))


def run(server: M.ScriptedServer) -> str:
    return make_agent(server).run_sync("What's the weather in Paris?").output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pydai.rewind"
    unpatch = patch_openai()
    try:
        rec = M.ScriptedServer(); script(rec)
        with rewind.record(path):
            rec_out = run(rec)
        print("RECORD:", repr(rec_out), "| calls:", len(rec.calls))

        rep = M.ScriptedServer(); script(rep); rep.poison()
        with rewind.replay(path):
            rep_out = run(rep)
        print("REPLAY:", repr(rep_out), "| live calls:", len(rep.calls))

        ok = rec_out == rep_out and len(rep.calls) == 0
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
