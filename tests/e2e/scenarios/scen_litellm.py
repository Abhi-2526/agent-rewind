"""REAL litellm usage under rewind's patch_litellm, over a poisonable
MockTransport (litellm -> openai provider -> our transport). Record live, then
replay with the transport POISONED to prove offline replay touches no socket.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from openai import OpenAI
import litellm
import rewind
from rewind.trace import Trace
from rewind.integrations import patch_litellm
import mockllm as M


def make_client(server: M.ScriptedServer) -> OpenAI:
    return OpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                  http_client=httpx.Client(transport=server.transport()))


def call(server: M.ScriptedServer, text: str) -> str:
    r = litellm.completion(
        model="gpt-4o", messages=[{"role": "user", "content": text}],
        api_key="sk-test", base_url="https://mock.test/v1",
        client=make_client(server),
    )
    return r.choices[0].message.content


def redact(ev):
    """Realistic redactor: the live `client` object isn't serializable and its
    repr isn't process-stable -- drop it from the recorded request so the
    fingerprint is over (model, messages) only."""
    kw = ev.get("request", {}).get("kwargs", {})
    if "client" in kw:
        kw = {k: v for k, v in kw.items() if k != "client"}
        ev = {**ev, "request": {**ev["request"], "kwargs": kw}}
    return ev


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/litellm.rewind"
    fails = []
    unpatch = patch_litellm()
    try:
        rec_srv = M.ScriptedServer(); rec_srv.queue_chat(M.chat_message("The capital of France is Paris."))
        with rewind.record(path, redact=redact):
            rec = call(rec_srv, "capital of France?")
        events = len(Trace.load(path).events)
        print(f"RECORD -> {rec!r}; events={events}; live calls={rec_srv.calls}")
        if rec != "The capital of France is Paris.":
            fails.append("record answer wrong")

        rep_srv = M.ScriptedServer(); rep_srv.queue_chat(M.chat_message("x")); rep_srv.poison()
        with rewind.replay(path, redact=redact):
            rep = call(rep_srv, "capital of France?")
        print(f"REPLAY -> {rep!r}; live calls (expect 0)={len(rep_srv.calls)}")
        if rep != "The capital of France is Paris.":
            fails.append(f"replay wrong: {rep!r}")
        if len(rep_srv.calls) != 0:
            fails.append("replay went live")

        acct = rewind.account(Trace.load(path))
        print(f"ACCOUNTING: {(acct.total_input_tokens, acct.total_output_tokens)}, "
              f"no-usage={acct.calls_without_usage}")
        if (acct.total_input_tokens, acct.total_output_tokens) != (10, 5):
            fails.append(f"accounting {(acct.total_input_tokens, acct.total_output_tokens)}")
    finally:
        unpatch()
    print("RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
