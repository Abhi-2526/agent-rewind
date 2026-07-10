"""REAL OpenAI Agents SDK STREAMING (Runner.run_streamed -> Responses API
stream=True) under rewind. Record the streamed run, then replay it offline
(poisoned) and assert the streamed text deltas match exactly.
"""
from __future__ import annotations
import sys, asyncio, warnings
warnings.simplefilter("ignore")

import httpx
from openai import AsyncOpenAI
import agents
from agents import Agent, Runner

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_openai
import mockllm as M


def stream_events() -> list[dict]:
    """A complete Responses stream the SDK's streaming agent accepts."""
    done = {"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-4o",
            "status": "completed",
            "output": [{"id": "msg_1", "type": "message", "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text",
                                     "text": "Streaming hello from the agent!",
                                     "annotations": []}]}],
            "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 8, "output_tokens": 6, "total_tokens": 14,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}
    prog = {**done, "status": "in_progress", "output": [], "usage": None}
    msg_e = {"id": "msg_1", "type": "message", "role": "assistant",
             "status": "in_progress", "content": []}
    msg_d = done["output"][0]
    part_e = {"type": "output_text", "text": "", "annotations": []}
    part_d = {"type": "output_text", "text": "Streaming hello from the agent!",
              "annotations": []}
    deltas = ["Streaming ", "hello ", "from ", "the ", "agent!"]
    raw = [
        {"type": "response.created", "response": prog},
        {"type": "response.in_progress", "response": prog},
        {"type": "response.output_item.added", "output_index": 0, "item": msg_e},
        {"type": "response.content_part.added", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "part": part_e},
    ]
    for d in deltas:
        raw.append({"type": "response.output_text.delta", "item_id": "msg_1",
                    "output_index": 0, "content_index": 0, "delta": d, "logprobs": []})
    raw += [
        {"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "text": "Streaming hello from the agent!", "logprobs": []},
        {"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "part": part_d},
        {"type": "response.output_item.done", "output_index": 0, "item": msg_d},
        {"type": "response.completed", "response": done},
    ]
    for i, e in enumerate(raw):
        e["sequence_number"] = i
    return raw


def make_client(server: M.ScriptedServer) -> AsyncOpenAI:
    return AsyncOpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                       http_client=httpx.AsyncClient(transport=server.transport()))


async def stream_run(server: M.ScriptedServer) -> str:
    agents.set_default_openai_client(make_client(server), use_for_tracing=False)
    agents.set_default_openai_api("responses"); agents.set_tracing_disabled(True)
    agent = Agent(name="Streamer", instructions="Stream a greeting.", model="gpt-4o")
    result = Runner.run_streamed(agent, "hi")
    texts = []
    async for ev in result.stream_events():
        if ev.type == "raw_response_event" and getattr(ev.data, "type", "") == "response.output_text.delta":
            texts.append(ev.data.delta)
    return "".join(texts)


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agents_stream.rewind"
    fails = []
    unpatch = patch_openai()
    try:
        rec_srv = M.ScriptedServer(); rec_srv.queue_response_stream(stream_events())
        with rewind.record(path):
            rec = asyncio.run(stream_run(rec_srv))
        print(f"RECORD streamed deltas -> {rec!r}; events={len(Trace.load(path).events)}")
        if rec != "Streaming hello from the agent!":
            fails.append(f"record stream text {rec!r}")

        rep_srv = M.ScriptedServer(); rep_srv.queue_response_stream(stream_events()); rep_srv.poison()
        with rewind.replay(path):
            rep = asyncio.run(stream_run(rep_srv))
        print(f"REPLAY streamed deltas -> {rep!r}; live calls (expect 0)={len(rep_srv.calls)}")
        if rep != rec:
            fails.append(f"replay stream text differs: {rep!r}")
        if len(rep_srv.calls) != 0:
            fails.append("stream replay went live")
    finally:
        unpatch()
    print("RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
