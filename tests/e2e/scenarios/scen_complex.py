"""Drive the complex multi-agent system (OpenAI Agents SDK orchestrator +
sub-agents + tools over the Responses API) under rewind: record the live
run against the scripted router server, then replay it offline against a
POISONED server and assert the identical typed final output."""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from openai import AsyncOpenAI
import agents
from agents import Runner

import complex_agent as CA


def make_client(server: CA.RouterServer) -> AsyncOpenAI:
    return AsyncOpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                       http_client=httpx.AsyncClient(transport=server.transport()))


def run(server: CA.RouterServer):
    agents.set_default_openai_client(make_client(server), use_for_tracing=False)
    agents.set_default_openai_api("responses")
    agents.set_tracing_disabled(True)
    result = Runner.run_sync(CA.build_orchestrator(),
                             "Analyze AAPL vs MSFT over the last year.")
    return result.final_output


def main() -> int:
    import rewind
    from rewind.integrations import patch_openai

    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/complex.rewind"
    unpatch = patch_openai()
    try:
        srv = CA.RouterServer()
        with rewind.record(path):
            recorded = run(srv)
        print(f"RECORD: llm calls={srv.calls} final={type(recorded).__name__}")

        poisoned = CA.RouterServer()
        poisoned.poisoned = True  # any live call now fails loudly
        with rewind.replay(path):
            replayed = run(poisoned)
        print(f"REPLAY: live calls={poisoned.calls} final={type(replayed).__name__}")

        ok = (
            type(replayed).__name__ == type(recorded).__name__
            and getattr(replayed, "winner", None) == getattr(recorded, "winner", None)
            and poisoned.calls == 0
        )
        print(f"final_output: {recorded}")
        print("RESULT: PASS" if ok else "RESULT: FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
