"""REAL openai SDK agent that stamps a VOLATILE timestamp into every prompt
(the classic thing that breaks strict replay). Proves the new `normalize=` hook:
- without normalize: a second run (different timestamp) DIVERGES under strict.
- with the same normalize at record+replay: it replays fully OFFLINE.
"""
from __future__ import annotations
import re
import sys
import warnings

warnings.simplefilter("ignore")

import httpx
from openai import OpenAI

import rewind
from rewind.errors import DivergenceError
from rewind.trace import Trace
from rewind.integrations import patch_openai
import mockllm as M

fails = []

# A realistic volatile normalizer: blank out ISO-8601 timestamps and uuids
# ANYWHERE in the request identity (prompt content included).
_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def normalize(request):
    import json
    blob = json.dumps(request)
    blob = _TS.sub("<TS>", blob)
    blob = _UUID.sub("<UUID>", blob)
    return json.loads(blob)


def make_client(server):
    return OpenAI(api_key="sk-test", base_url="https://mock.test/v1",
                  http_client=httpx.Client(transport=server.transport()))


def agent(server, stamp):
    """One 'agent step' whose prompt embeds a per-run timestamp."""
    r = make_client(server).chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user",
                   "content": f"[{stamp}] session 5f8c2a1b-1111-2222-3333-444455556666: what is 2+2?"}],
    )
    return r.choices[0].message.content


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/volatile.rewind"
    unpatch = patch_openai()
    try:
        # RECORD at timestamp T1, with normalize.
        rec_srv = M.ScriptedServer(); rec_srv.queue_chat(M.chat_message("2+2 = 4."))
        with rewind.record(path, normalize=normalize):
            rec = agent(rec_srv, "2026-07-10T09:00:00")
        print(f"RECORD -> {rec!r}; events={len(Trace.load(path).events)}")
        if rec != "2+2 = 4.":
            fails.append("record answer wrong")

        # CONTROL: replay at a DIFFERENT timestamp WITHOUT normalize -> diverges.
        ctrl = M.ScriptedServer(); ctrl.queue_chat(M.chat_message("x")); ctrl.poison()
        diverged = False
        try:
            with rewind.replay(path):
                agent(ctrl, "2026-07-10T18:30:00")
        except DivergenceError:
            diverged = True
        except AssertionError:
            diverged = True  # poison fired: it went live because id mismatched
        print(f"CONTROL (no normalize, new timestamp) -> diverged={diverged} (expect True)")
        if not diverged:
            fails.append("control did not diverge -- volatile field not exercised")

        # FIX: replay at a DIFFERENT timestamp WITH the same normalize -> offline.
        rep_srv = M.ScriptedServer(); rep_srv.queue_chat(M.chat_message("x")); rep_srv.poison()
        with rewind.replay(path, normalize=normalize):
            rep = agent(rep_srv, "2026-07-10T18:30:00")
        print(f"FIX (normalize, new timestamp) -> {rep!r}; live calls={len(rep_srv.calls)} (expect 0)")
        if rep != "2+2 = 4.":
            fails.append(f"normalize replay wrong: {rep!r}")
        if len(rep_srv.calls) != 0:
            fails.append("normalize replay went live")
    finally:
        unpatch()
    print("RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
