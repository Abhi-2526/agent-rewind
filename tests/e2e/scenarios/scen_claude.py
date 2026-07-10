"""REAL pydantic-ai Agent backed by CLAUDE (Anthropic Messages API, anthropic
0.116) over MockTransport. Multi-turn tool use: weather tool -> final answer.
Tests rewind's patch_anthropic against a real framework + current anthropic SDK.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from anthropic import AsyncAnthropic
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_anthropic
import mockllm as M


def make_agent(server: M.ScriptedServer) -> Agent:
    client = AsyncAnthropic(api_key="sk-ant-test", base_url="https://mock.test",
                            http_client=httpx.AsyncClient(transport=server.transport()))
    model = AnthropicModel("claude-sonnet-4-20250514",
                           provider=AnthropicProvider(anthropic_client=client))
    agent = Agent(model, system_prompt="Use the weather tool then answer.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"{city}: 21C, sunny."

    return agent


def script(server: M.ScriptedServer) -> None:
    server.queue_message(M.msg_tool_use("get_weather", {"city": "Paris"}, tool_id="toolu_1"))
    server.queue_message(M.msg_text("The weather in Paris is 21C and sunny."))


def run(server: M.ScriptedServer) -> str:
    return make_agent(server).run_sync("What's the weather in Paris?").output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude.rewind"
    unpatch = patch_anthropic()
    try:
        rec = M.ScriptedServer(); script(rec)
        with rewind.record(path):
            rec_out = run(rec)
        print("RECORD:", repr(rec_out), "| calls:", len(rec.calls), "| events:",
              [e.name for e in Trace.load(path).events])

        rep = M.ScriptedServer(); script(rep); rep.poison()
        with rewind.replay(path):
            rep_out = run(rep)
        print("REPLAY:", repr(rep_out), "| live calls:", len(rep.calls))

        acct = rewind.account(Trace.load(path))
        print("ACCOUNTING:", (acct.total_input_tokens, acct.total_output_tokens), "expected (22,13)")

        ok = (rec_out == rep_out and len(rep.calls) == 0
              and (acct.total_input_tokens, acct.total_output_tokens) == (22, 13))
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
