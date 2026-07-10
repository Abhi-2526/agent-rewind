"""REAL langchain_openai structured output (`with_structured_output`) over
MockTransport -- the path LangGraph uses for typed final answers. Exercises
rewind's chat.completions parse / with_raw_response.parse revival."""
from __future__ import annotations
import sys, warnings
warnings.simplefilter("ignore")

import httpx, pydantic
from langchain_openai import ChatOpenAI

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_openai
import mockllm as M


class Weather(pydantic.BaseModel):
    city: str
    temp_c: int
    conditions: str


def make_model(server):
    return ChatOpenAI(model="gpt-4o", api_key="sk-test", base_url="https://mock.test/v1",
                      http_client=httpx.Client(transport=server.transport()),
                      http_async_client=httpx.AsyncClient(transport=server.transport()),
                      temperature=0)


def chat_structured_body():
    # langchain json_schema structured output: the model returns JSON as content.
    return M.chat_message('{"city": "Paris", "temp_c": 21, "conditions": "sunny"}')


def run(server) -> Weather:
    model = make_model(server).with_structured_output(Weather)
    return model.invoke("What's the weather in Paris?")


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/lg_struct.rewind"
    unpatch = patch_openai()
    try:
        rec = M.ScriptedServer(); rec.queue_chat(chat_structured_body())
        with rewind.record(path):
            rec_out = run(rec)
        print("RECORD:", rec_out, "| event:", Trace.load(path).events[0].name)

        rep = M.ScriptedServer(); rep.queue_chat(chat_structured_body()); rep.poison()
        with rewind.replay(path):
            rep_out = run(rep)
        print("REPLAY:", rep_out, "| live calls:", len(rep.calls))

        ok = (rec_out == rep_out == Weather(city="Paris", temp_c=21, conditions="sunny")
              and len(rep.calls) == 0)
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        unpatch()


if __name__ == "__main__":
    raise SystemExit(main())
