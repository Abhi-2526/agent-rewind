"""REAL frameworks driven into an API ERROR under rewind, then REPLAYED offline.

An LLM call that raises at record time (mock returns HTTP 500 / 529) must be
recorded as an error event; on replay rewind must re-raise it (as ReplayedError)
at the same step WITHOUT touching the network -- the recorded failure is served
from the trace, so a flaky/broken agent run is reproducible at $0.

  1) OpenAI 500 through LangChain ChatOpenAI  -> openai.InternalServerError
  2) Anthropic 529 through pydantic-ai + Claude -> anthropic.APIStatusError

Both must: record exactly 1 error event, then replay-poisoned re-raise
ReplayedError with the original type name preserved and 0 live calls.
"""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx
from langchain_openai import ChatOpenAI
from anthropic import AsyncAnthropic
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

import rewind
from rewind.errors import ReplayedError
from rewind.trace import Trace
from rewind.integrations import patch_openai, patch_anthropic
import mockllm as M

fails = []


def expect_raises(label, fn):
    """Run fn(); return the exception it raised (fail the scenario if none)."""
    try:
        fn()
    except BaseException as e:  # noqa: BLE001 -- we WANT whatever surfaced
        return e
    fails.append(f"{label}: expected an exception, none raised")
    return None


def replayed_in_chain(exc) -> bool:
    """Walk __cause__/__context__ to prove the failure came from the trace even
    when a framework re-wraps the (now catchable) replayed provider error."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ReplayedError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def assert_parity(label, rec_exc, rep_exc, live_calls):
    """The core invariant: replay reproduces the SAME framework-level exception
    type as record, OFFLINE, and that failure traces back to a ReplayedError."""
    if rec_exc is None or rep_exc is None:
        return
    if not isinstance(rep_exc, type(rec_exc)):
        fails.append(f"{label}: replay {type(rep_exc).__name__} != record "
                     f"{type(rec_exc).__name__} (no parity)")
    if live_calls != 0:
        fails.append(f"{label}: error replay went live ({live_calls} calls)")
    if not replayed_in_chain(rep_exc):
        fails.append(f"{label}: replayed exception not traceable to ReplayedError")


# -- 1) OpenAI 500 through LangChain -------------------------------------------
def openai_error_check(path):
    def call(server):
        model = ChatOpenAI(model="gpt-4o", api_key="sk-test",
                           base_url="https://mock.test/v1", max_retries=0,
                           http_client=httpx.Client(transport=server.transport()))
        return model.invoke("hi")

    unpatch = patch_openai()
    try:
        rec = M.ScriptedServer(); rec.queue_chat_error(500, "internal boom")
        with rewind.record(path):
            err = expect_raises("openai record", lambda: call(rec))
        evs = Trace.load(path).events
        rec_type = type(err).__name__ if err else "?"
        print(f"[openai] RECORD raised {rec_type}: {str(err)[:60]!r}; "
              f"events={len(evs)}; error_recorded={bool(evs and evs[0].error)}")
        if len(evs) != 1 or not evs[0].error:
            fails.append(f"openai: expected 1 error event, got {len(evs)} "
                         f"error={evs[0].error if evs else None}")
        else:
            print(f"           recorded error dict = {evs[0].error}")

        rep = M.ScriptedServer(); rep.queue_chat_error(500, "internal boom"); rep.poison()
        with rewind.replay(path):
            rerr = expect_raises("openai replay", lambda: call(rep))
        print(f"[openai] REPLAY raised {type(rerr).__name__}; "
              f"catchable as InternalServerError={isinstance(rerr, __import__('openai').InternalServerError)}; "
              f"live calls={len(rep.calls)} (expect 0)")
        assert_parity("openai", err, rerr, len(rep.calls))
    finally:
        unpatch()


# -- 2) Anthropic 529 through pydantic-ai + Claude -----------------------------
def anthropic_error_check(path):
    def call(server):
        client = AsyncAnthropic(api_key="sk-ant-test", base_url="https://mock.test",
                                max_retries=0,
                                http_client=httpx.AsyncClient(transport=server.transport()))
        model = AnthropicModel("claude-sonnet-4-20250514",
                               provider=AnthropicProvider(anthropic_client=client))
        agent = Agent(model, system_prompt="Answer briefly.")
        return agent.run_sync("hi").output

    unpatch = patch_anthropic()
    try:
        rec = M.ScriptedServer(); rec.queue_message_error(529, "overloaded")
        with rewind.record(path):
            err = expect_raises("anthropic record", lambda: call(rec))
        evs = Trace.load(path).events
        rec_type = type(err).__name__ if err else "?"
        print(f"[claude] RECORD raised {rec_type}: {str(err)[:60]!r}; "
              f"events={len(evs)}; error_recorded={bool(evs and evs[0].error)}")
        if len(evs) != 1 or not evs[0].error:
            fails.append(f"claude: expected 1 error event, got {len(evs)} "
                         f"error={evs[0].error if evs else None}")
        else:
            print(f"           recorded error dict = {evs[0].error}")

        rep = M.ScriptedServer(); rep.queue_message_error(529, "overloaded"); rep.poison()
        with rewind.replay(path):
            rerr = expect_raises("anthropic replay", lambda: call(rep))
        # pydantic-ai's `except anthropic.APIStatusError` now CATCHES the
        # replayed error (it is a genuine OverloadedError subclass) and re-wraps
        # it into ModelHTTPError -- exactly as at record. That is the fix:
        # replay converges with record instead of leaking a raw ReplayedError.
        print(f"[claude] REPLAY raised {type(rerr).__name__} "
              f"(record raised {type(err).__name__}); "
              f"traces to ReplayedError={replayed_in_chain(rerr)}; "
              f"live calls={len(rep.calls)} (expect 0)")
        assert_parity("claude", err, rerr, len(rep.calls))
    finally:
        unpatch()


if __name__ == "__main__":
    openai_error_check(sys.argv[1] if len(sys.argv) > 1 else "/tmp/err_openai.rewind")
    anthropic_error_check(sys.argv[2] if len(sys.argv) > 2 else "/tmp/err_claude.rewind")
    print("\nRESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    sys.exit(1 if fails else 0)
