"""A production-shaped MULTI-AGENT system on the real OpenAI Agents SDK:

  Orchestrator (entry)
    - input guardrail: must be a finance question
    - tools: fetch_market_data  (MarketDataAgent  as a tool)
             run_calculations   (CalcAgent        as a tool)
             create_ticket      (a plain function tool)
    - handoff: ReportWriter (structured AnalysisReport output)

  MarketDataAgent: get_stock_price, get_historical_prices, get_company_news
  CalcAgent:       compute_return, compute_volatility

Deterministic by construction: every tool is a PURE function of its args (tools
re-run on replay -- rewind records only LLM calls), and the mock "model" is a
content-aware router (below) that returns the same action for the same request,
so parallel/interleaved execution can't desync it.
"""
from __future__ import annotations
import json
from typing import Any

import httpx
from pydantic import BaseModel
from agents import (
    Agent, function_tool, input_guardrail, GuardrailFunctionOutput,
    RunContextWrapper,
)


# -- structured final output --------------------------------------------------
class AnalysisReport(BaseModel):
    summary: str
    winner: str
    tickers: list[str]


# -- pure, deterministic tools ------------------------------------------------
_PRICES = {"AAPL": 150.0, "MSFT": 300.0}
_RETURNS = {"AAPL": 0.22, "MSFT": 0.18}


@function_tool
def get_stock_price(ticker: str) -> str:
    return f"{ticker} price: ${_PRICES.get(ticker, 0.0):.2f}"


@function_tool
def get_historical_prices(ticker: str) -> str:
    base = _PRICES.get(ticker, 100.0)
    return f"{ticker} 1y ago: ${base * 0.8:.2f}, now: ${base:.2f}"


@function_tool
def get_company_news(ticker: str) -> str:
    # Deterministic "failure": news feed is down for AAPL (same every run, so
    # record and replay both hit it identically).
    if ticker == "AAPL":
        raise RuntimeError("news provider timeout for AAPL")
    return f"{ticker} news: strong quarter."


@function_tool
def compute_return(ticker: str) -> str:
    return f"{ticker} annual return: {_RETURNS.get(ticker, 0.0) * 100:.0f}%"


@function_tool
def compute_volatility(ticker: str) -> str:
    return f"{ticker} volatility: {'high' if ticker == 'AAPL' else 'moderate'}"


@function_tool
def create_ticket(title: str) -> str:
    return f"ticket TICK-42 created: {title}"


# -- sub-agents (tagged instructions so the router can identify the caller) ----
market_data_agent = Agent(
    name="MarketDataAgent",
    instructions="[AGENT:market] Fetch price, history, and news for the ticker.",
    tools=[get_stock_price, get_historical_prices, get_company_news],
    model="gpt-4o",
)

calc_agent = Agent(
    name="CalcAgent",
    instructions="[AGENT:calc] Compute return and volatility for the tickers.",
    tools=[compute_return, compute_volatility],
    model="gpt-4o",
)

report_writer = Agent(
    name="ReportWriter",
    instructions="[AGENT:writer] Produce the final structured analysis report.",
    output_type=AnalysisReport,
    model="gpt-4o",
)


@input_guardrail
async def finance_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, user_input: Any
) -> GuardrailFunctionOutput:
    text = user_input if isinstance(user_input, str) else str(user_input)
    ok = any(t in text for t in ("AAPL", "MSFT", "stock", "analyze", "Analyze"))
    return GuardrailFunctionOutput(
        output_info={"is_finance": ok}, tripwire_triggered=not ok
    )


def build_orchestrator() -> Agent:
    return Agent(
        name="Orchestrator",
        instructions="[AGENT:orch] Analyze the tickers: fetch data, run calcs, "
                     "then hand off to ReportWriter.",
        tools=[
            market_data_agent.as_tool("fetch_market_data", "Fetch market data for a ticker"),
            calc_agent.as_tool("run_calculations", "Compute return & volatility"),
            create_ticket,
        ],
        handoffs=[report_writer],
        input_guardrails=[finance_guardrail],
        model="gpt-4o",
    )


# -- content-aware mock "model" (Responses API router) ------------------------
def _resp(output_items: list[dict], *, rid="r", in_tok=20, out_tok=10) -> dict:
    return {
        "id": rid, "object": "response", "created_at": 0, "model": "gpt-4o-2024-08-06",
        "status": "completed", "output": output_items,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }


def _fc(name: str, args: dict, *, cid: str) -> dict:
    return {"id": f"fc_{cid}", "type": "function_call", "status": "completed",
            "call_id": cid, "name": name, "arguments": json.dumps(args)}


def _msg(text: str) -> dict:
    return {"id": "m", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def _agent_tag(instructions: str) -> str:
    for tag in ("orch", "market", "calc", "writer"):
        if f"[AGENT:{tag}]" in (instructions or ""):
            return tag
    return "?"


def _tool_outputs(inp: list) -> list[dict]:
    return [i for i in inp if isinstance(i, dict) and i.get("type") == "function_call_output"]


def _names_called(inp: list) -> set[str]:
    # names of function_calls already issued in this conversation
    out = set()
    for i in inp:
        if isinstance(i, dict) and i.get("type") == "function_call":
            out.add(i.get("name"))
    return out


def route(body: dict) -> dict:
    """Deterministic 'model': decide the next action from the request content."""
    tag = _agent_tag(body.get("instructions", ""))
    inp = body.get("input") or []
    if isinstance(inp, str):
        inp = [{"type": "message", "role": "user", "content": inp}]
    outs = _tool_outputs(inp)
    called = _names_called(inp)

    if tag == "orch":
        # ticker under analysis is fixed to AAPL vs MSFT
        if "fetch_market_data" not in called:
            return _resp([_fc("fetch_market_data", {"input": "AAPL"}, cid="o1")])
        if len([o for o in outs]) == 1:
            return _resp([_fc("fetch_market_data", {"input": "MSFT"}, cid="o2")])
        if "run_calculations" not in called:
            return _resp([_fc("run_calculations", {"input": "AAPL and MSFT"}, cid="o3")])
        if "create_ticket" not in called:
            return _resp([_fc("create_ticket", {"title": "AAPL vs MSFT analysis"}, cid="o4")])
        # everything gathered -> hand off to the writer
        return _resp([_fc("transfer_to_reportwriter", {}, cid="o5")])

    if tag == "market":
        ticker = "AAPL" if "AAPL" in json.dumps(inp) else "MSFT"
        if "get_stock_price" not in called:
            return _resp([_fc("get_stock_price", {"ticker": ticker}, cid="m1")])
        if "get_historical_prices" not in called:
            return _resp([_fc("get_historical_prices", {"ticker": ticker}, cid="m2")])
        if "get_company_news" not in called:
            return _resp([_fc("get_company_news", {"ticker": ticker}, cid="m3")])
        # news may have failed (AAPL) -- summarize regardless
        return _resp([_msg(f"Collected {ticker} price, history, and news.")])

    if tag == "calc":
        if "compute_return" not in called:
            # PARALLEL tool calls: return + volatility for both tickers at once
            return _resp([
                _fc("compute_return", {"ticker": "AAPL"}, cid="c1"),
                _fc("compute_return", {"ticker": "MSFT"}, cid="c2"),
                _fc("compute_volatility", {"ticker": "AAPL"}, cid="c3"),
                _fc("compute_volatility", {"ticker": "MSFT"}, cid="c4"),
            ])
        return _resp([_msg("AAPL 22% (high vol), MSFT 18% (moderate vol).")])

    if tag == "writer":
        report = {"summary": "AAPL outperformed MSFT (22% vs 18%) with higher volatility.",
                  "winner": "AAPL", "tickers": ["AAPL", "MSFT"]}
        return _resp([_msg(json.dumps(report))])

    return _resp([_msg("done")])


class RouterServer:
    """httpx.MockTransport server whose 'model' is the deterministic router."""
    def __init__(self) -> None:
        self.poisoned = False
        self.calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.poisoned:
            raise AssertionError(f"LIVE NETWORK during replay: {request.url}")
        self.calls += 1
        body = json.loads(request.content or b"{}")
        return httpx.Response(200, json=route(body))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
