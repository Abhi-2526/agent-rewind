"""REAL pydantic-ai Agent (GoogleModel) driven over MockTransport.

`pydantic_ai.providers.google.GoogleProvider` constructs the real
`google.genai.Client` (confirmed by reading its source), so this exercises
`patch_gemini()` through a real multi-step tool-calling agent, not just
direct SDK calls.

Discovered by running this scenario for real (not assumed): pydantic-ai's
Google backend invents its own `pyd_ai_<32-hex>` correlation id per tool
call -- unlike Cohere/Mistral, Gemini's own function_call/function_response
protocol has no id field of its own to echo back, so pydantic-ai fabricates
one CLIENT-SIDE and re-embeds it in the follow-up turn's history. That id is
fresh every run, so it diverges strict replay exactly like the volatile
timestamp in scen_volatile.py -- fixed the same way, with `normalize=`.
"""
from __future__ import annotations
import re
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

import rewind
from rewind.integrations import patch_gemini
import mockllm as M

_PYD_AI_ID = re.compile(r"pyd_ai_[0-9a-f]{32}")


def normalize(request):
    import json
    blob = json.dumps(request)
    blob = _PYD_AI_ID.sub("<PYD_AI_ID>", blob)
    return json.loads(blob)


def make_agent(server: M.ScriptedServer) -> Agent:
    provider = GoogleProvider(
        api_key="g-test", http_client=httpx.AsyncClient(transport=server.transport()),
    )
    model = GoogleModel("gemini-2.0-flash", provider=provider)
    agent = Agent(model, system_prompt="Answer using the weather and time tools.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"{city}: 21C, sunny."

    @agent.tool_plain
    def get_time(city: str) -> str:
        return f"{city}: 14:30."

    return agent


def script(server: M.ScriptedServer) -> None:
    server.queue_gemini(M.gemini_function_call("get_weather", {"city": "Paris"}))
    server.queue_gemini(M.gemini_function_call("get_time", {"city": "Paris"}))
    server.queue_gemini(M.gemini_message("Paris is 21C and sunny; local time 14:30."))


def run_agent(server: M.ScriptedServer) -> str:
    return make_agent(server).run_sync("Weather and time in Paris?").output


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gemini.rewind"
    unpatch = patch_gemini()
    try:
        rec = M.ScriptedServer(); script(rec)
        with rewind.record(path, normalize=normalize):
            rec_out = run_agent(rec)
        print("RECORD final:", repr(rec_out))
        print("RECORD provider calls:", len(rec.calls), rec.calls)

        rep = M.ScriptedServer(); script(rep); rep.poison()
        with rewind.replay(path, normalize=normalize):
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
