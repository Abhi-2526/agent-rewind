"""The PRODUCTION case: an agent that RECOVERS from a transient provider error.

A real agent commonly does:  try: call() except RateLimitError: retry/fallback().
At RECORD that yields TWO events -- the error, then the successful retry -- and
the agent returns a good answer. The question this probes: does REPLAY reproduce
the whole recover-from-error sequence offline?

rewind replays a recorded error as an instance that is BOTH the original
provider class and ReplayedError (see errors.make_replayed_error), so the
agent's `except openai.InternalServerError` recovery path must reproduce
offline. This script asserts exactly that, end to end, over the real SDK.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
import openai
from openai import OpenAI

import rewind
from rewind.errors import ReplayedError
from rewind.trace import Trace
from rewind.integrations import patch_openai
import mockllm as M


def agent_with_retry(server):
    """One 'agent step' with real recover-on-error logic (catches the SDK's
    own exception class, then retries)."""
    client = OpenAI(api_key="sk-test", base_url="https://mock.test/v1", max_retries=0,
                    http_client=httpx.Client(transport=server.transport()))

    def once():
        r = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        return r.choices[0].message.content

    try:
        return once()
    except openai.InternalServerError:
        return once()  # recovery: retry after the transient 500


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/err_recover.rewind"
    unpatch = patch_openai()
    try:
        # RECORD: first call 500, second call succeeds -> agent recovers.
        rec = M.ScriptedServer()
        rec.queue_chat_error(500, "transient"); rec.queue_chat(M.chat_message("Recovered answer."))
        with rewind.record(path):
            rec_out = agent_with_retry(rec)
        evs = Trace.load(path).events
        print(f"RECORD -> {rec_out!r}; events={len(evs)} "
              f"(kinds: {[('error' if e.error else 'ok') for e in evs]}); live calls={len(rec.calls)}")

        # REPLAY poisoned: can the agent recover from the *replayed* error?
        rep = M.ScriptedServer()
        rep.queue_chat_error(500, "transient"); rep.queue_chat(M.chat_message("x")); rep.poison()
        replay_out = None; replay_exc = None
        with rewind.replay(path):
            try:
                replay_out = agent_with_retry(rep)
            except BaseException as e:  # noqa: BLE001
                replay_exc = e
        if replay_exc is not None:
            print(f"REPLAY -> RAISED {type(replay_exc).__name__}: {str(replay_exc)[:70]!r}; "
                  f"live calls={len(rep.calls)}")
        else:
            print(f"REPLAY -> {replay_out!r}; live calls={len(rep.calls)}")

        recovered_on_replay = replay_exc is None and replay_out == rec_out
        print(f"  record recovered & returned {rec_out!r}")
        if recovered_on_replay:
            print("  replay ALSO recovered offline -> error-recovery reproduces.")
            print("RESULT: PASS")
            return 0
        if isinstance(replay_exc, ReplayedError):
            print("  replay did NOT recover: the recovery except-clause missed the")
            print("  replayed error -- the original-class contract regressed.")
        else:
            print(f"  replay diverged in another way: {replay_exc!r}")
        print("RESULT: FAIL")
        return 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
