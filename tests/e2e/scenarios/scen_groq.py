"""REAL LangGraph create_react_agent (langgraph 1.x + langchain-groq) driven
over MockTransport. `langchain_groq.ChatGroq` constructs the real `groq.Groq`/
`AsyncGroq` SDK clients (confirmed by reading its `validate_environment` --
unlike `langchain_together.ChatTogether`, which secretly wraps
`openai.OpenAI(base_url=...)` and never touches the `together` package), so
this is a genuine exercise of `patch_groq()` through a real multi-turn
tool-calling agent, not just direct SDK calls.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

import rewind
from rewind.integrations import patch_groq
import mockllm as M


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"{city}: 21C, sunny."


@tool
def get_time(city: str) -> str:
    """Get the local time for a city."""
    return f"{city}: 14:30."


def make_model(server: M.ScriptedServer) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile", api_key="gsk-test", base_url="https://mock.test",
        http_client=httpx.Client(transport=server.transport()),
        http_async_client=httpx.AsyncClient(transport=server.transport()),
        temperature=0,
    )


def script(server: M.ScriptedServer) -> None:
    server.queue_chat(M.chat_tool_call("get_weather", {"city": "Paris"}, call_id="call_w"))
    server.queue_chat(M.chat_tool_call("get_time", {"city": "Paris"}, call_id="call_t"))
    server.queue_chat(M.chat_message("Paris is 21C and sunny; local time 14:30."))


def run_agent(server: M.ScriptedServer) -> str:
    agent = create_react_agent(make_model(server), [get_weather, get_time])
    result = agent.invoke({"messages": [("user", "Weather and time in Paris?")]})
    return result["messages"][-1].content


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/groq.rewind"
    unpatch = patch_groq()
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
