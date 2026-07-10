"""REAL LangChain ChatOpenAI streaming (chat.completions stream=True) over
MockTransport. Streaming is rewind's most intricate path; this drives it through
a real framework: record the token stream, replay it offline chunk-for-chunk.
Also does a pydantic-ai accounting+fork surface check.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from langchain_openai import ChatOpenAI

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_openai
import mockllm as M

fails = []


def _chunk(delta: dict, finish=None) -> dict:
    return {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 0,
            "model": "gpt-4o-2024-08-06",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def stream_events() -> list[dict]:
    return [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"content": "Hello"}),
        _chunk({"content": ", streamed"}),
        _chunk({"content": " world!"}),
        _chunk({}, finish="stop"),
    ]


def make_model(server):
    return ChatOpenAI(model="gpt-4o", api_key="sk-test", base_url="https://mock.test/v1",
                      http_client=httpx.Client(transport=server.transport()),
                      http_async_client=httpx.AsyncClient(transport=server.transport()),
                      temperature=0)


def run_stream(server) -> str:
    tokens = []
    for chunk in make_model(server).stream("Say hello"):
        tokens.append(chunk.content)
    return "".join(tokens)


# -- 1) STREAMING through LangChain --------------------------------------------
def streaming_check(path):
    unpatch = patch_openai()
    try:
        rec = M.ScriptedServer(); rec.queue_chat_stream(stream_events())
        with rewind.record(path):
            rec_out = run_stream(rec)
        print(f"[stream] RECORD -> {rec_out!r}; calls={len(rec.calls)}")

        rep = M.ScriptedServer(); rep.queue_chat_stream(stream_events()); rep.poison()
        with rewind.replay(path):
            rep_out = run_stream(rep)
        print(f"[stream] REPLAY -> {rep_out!r}; live calls={len(rep.calls)}")
        if rec_out != rep_out or rep_out != "Hello, streamed world!":
            fails.append(f"stream mismatch: {rec_out!r} vs {rep_out!r}")
        if len(rep.calls) != 0:
            fails.append("stream replay went live")
    finally:
        unpatch()


# -- 2) pydantic-ai accounting + fork -----------------------------------------
def pydantic_surface(path):
    import scen_pydantic_ai as P
    acct = rewind.account(Trace.load(path))
    got = (acct.total_input_tokens, acct.total_output_tokens)
    print(f"[pydai] accounting = {got} (expected (34,21))")
    if got != (34, 21):
        fails.append(f"pydai accounting {got}")
    unpatch = patch_openai()
    try:
        live = M.ScriptedServer(); live.queue_chat(M.chat_message("FORKED pydai answer."))
        with rewind.fork(path, at=2):
            out = P.run(live)
        print(f"[pydai] fork suffix live -> {out!r}; live calls={len(live.calls)}")
        if "FORKED" not in out:
            fails.append(f"pydai fork not live: {out!r}")
    finally:
        unpatch()


if __name__ == "__main__":
    streaming_check(sys.argv[1] if len(sys.argv) > 1 else "/tmp/stream.rewind")
    pydantic_surface(sys.argv[2] if len(sys.argv) > 2 else "/tmp/pydai.rewind")
    print("\nRESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    sys.exit(1 if fails else 0)
