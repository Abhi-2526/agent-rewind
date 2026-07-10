"""Thread-pool concurrency + rewind. Honest scope:

A) RAW `concurrent.futures.ThreadPoolExecutor` (stdlib default does NOT copy
   contextvars) driving the real openai SDK -- the genuine gap:
     - without patch_thread_pool(): worker threads are session-less -> the calls
       are NOT recorded (ThreadlessCallWarning).
     - with patch_thread_pool(): all recorded, replay OFFLINE (match="parallel").

B) LangChain `.batch()` -- which uses LangChain's OWN ContextThreadPoolExecutor
   that copies context -- ALREADY records fine WITHOUT the fix. So well-behaved
   frameworks aren't affected; the gap is raw stdlib threads.
"""
from __future__ import annotations
import concurrent.futures as cf
import sys
import warnings

warnings.simplefilter("ignore")

import httpx
from openai import OpenAI

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_openai, patch_thread_pool
import mockllm as M

fails = []
CITIES = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid"}


def make_client(server):
    return OpenAI(api_key="sk-test", base_url="https://mock.test/v1", max_retries=0,
                  http_client=httpx.Client(transport=server.transport()))


def queue(server):
    for _country, city in CITIES.items():
        server.queue_chat(M.chat_message(f"The capital is {city}."))


def raw_fan_out(server):
    """Genuine raw ThreadPoolExecutor -- no context propagation by default."""
    client = make_client(server)

    def one(country):
        r = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": f"capital of {country}?"}])
        return r.choices[0].message.content

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        return sorted(ex.map(one, CITIES.keys()))


def part_a(path):
    # no fix -> session-less workers
    unpatch = patch_openai()
    try:
        srv = M.ScriptedServer(); queue(srv)
        with rewind.record(path):
            raw_fan_out(srv)
        n = len(Trace.load(path).events)
        print(f"[A raw pool, NO fix] events = {n} (expect 0: threadless)")
        if n != 0:
            fails.append(f"A/no-fix expected 0, got {n}")
    finally:
        unpatch()

    # with fix -> recorded + offline replay
    unpatch = patch_openai(); unpatch_tp = patch_thread_pool()
    try:
        rec_srv = M.ScriptedServer(); queue(rec_srv)
        with rewind.record(path):
            rec = raw_fan_out(rec_srv)
        n = len(Trace.load(path).events)
        print(f"[A raw pool, FIX] events = {n} (expect 4)")
        if n != 4:
            fails.append(f"A/fix expected 4, got {n}")
        rep_srv = M.ScriptedServer(); queue(rep_srv); rep_srv.poison()
        with rewind.replay(path, match="parallel"):
            rep = raw_fan_out(rep_srv)
        print(f"[A raw pool, FIX] REPLAY live calls = {len(rep_srv.calls)} (expect 0); match={rep == rec}")
        if rep != rec or len(rep_srv.calls) != 0:
            fails.append("A/fix replay not offline/equal")
    finally:
        unpatch_tp(); unpatch()


def part_b(path):
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        print("[B] langchain not available, skipping"); return

    def lc_batch(server):
        model = ChatOpenAI(model="gpt-4o", api_key="sk-test", base_url="https://mock.test/v1",
                           http_client=httpx.Client(transport=server.transport()),
                           max_retries=0, temperature=0)
        return sorted(r.content for r in model.batch([f"capital of {c}?" for c in CITIES]))

    unpatch = patch_openai()  # NOTE: no patch_thread_pool here
    try:
        srv = M.ScriptedServer(); queue(srv)
        with rewind.record(path):
            lc_batch(srv)
        n = len(Trace.load(path).events)
        print(f"[B LangChain .batch(), NO fix] events = {n} (expect 4: LC copies context itself)")
        if n != 4:
            fails.append(f"B expected 4, got {n}")
    finally:
        unpatch()


def main() -> int:
    part_a(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tp_a.rewind")
    part_b(sys.argv[2] if len(sys.argv) > 2 else "/tmp/tp_b.rewind")
    print("RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
