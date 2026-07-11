"""Stateful httpx.MockTransport LLM server for driving REAL agent frameworks
offline (no API keys, no network). Serves scripted responses per call for the
OpenAI Responses API (/responses), Chat Completions (/chat/completions --
also hit by Groq, Together, Fireworks, and Mistral, all Stainless/openai-
shaped-enough to share the same queue and body builders), Anthropic Messages
(/messages), Cohere v2 chat (/v2/chat), and Gemini generateContent (path
ending ":generateContent"). Streaming and not. `poison()` makes every
subsequent request raise -- used to prove rewind replay touches zero sockets.
"""
from __future__ import annotations

import json
from typing import Any, Callable

import httpx


class ScriptedServer:
    def __init__(self) -> None:
        self._responses: list[Any] = []      # queue for /responses
        self._chat: list[Any] = []            # queue for /chat/completions
        self._messages: list[Any] = []        # queue for /messages (anthropic)
        self._cohere: list[Any] = []          # queue for /v2/chat
        self._gemini: list[Any] = []          # queue for *:generateContent
        self.poisoned = False
        self.calls: list[str] = []            # path log
        self.request_bodies: list[dict] = []  # captured request JSON

    # -- scripting -----------------------------------------------------------
    def queue_response(self, body: dict) -> "ScriptedServer":
        self._responses.append(("json", body)); return self

    def queue_response_stream(self, events: list[dict]) -> "ScriptedServer":
        self._responses.append(("sse", events)); return self

    def queue_chat(self, body: dict) -> "ScriptedServer":
        self._chat.append(("json", body)); return self

    def queue_chat_stream(self, chunks: list[dict]) -> "ScriptedServer":
        self._chat.append(("sse", chunks)); return self

    def queue_message(self, body: dict) -> "ScriptedServer":
        self._messages.append(("json", body)); return self

    def queue_cohere(self, body: dict) -> "ScriptedServer":
        self._cohere.append(("json", body)); return self

    def queue_gemini(self, body: dict) -> "ScriptedServer":
        self._gemini.append(("json", body)); return self

    # -- error injection (drive a framework into an SDK exception) ------------
    def queue_chat_error(self, status: int = 500, message: str = "boom",
                         etype: str = "server_error") -> "ScriptedServer":
        self._chat.append(("error", (status, message, etype))); return self

    def queue_response_error(self, status: int = 500, message: str = "boom",
                             etype: str = "server_error") -> "ScriptedServer":
        self._responses.append(("error", (status, message, etype))); return self

    def queue_message_error(self, status: int = 529, message: str = "overloaded",
                            etype: str = "overloaded_error") -> "ScriptedServer":
        self._messages.append(("error", (status, message, etype))); return self

    def poison(self) -> None:
        self.poisoned = True

    def reset_cursor(self) -> None:
        # re-arm by re-queuing is caller's job; this just clears logs
        self.calls.clear(); self.request_bodies.clear()

    # -- transport handler ---------------------------------------------------
    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.poisoned:
            raise AssertionError(f"LIVE NETWORK during replay: {request.method} {request.url}")
        path = request.url.path
        self.calls.append(path)
        try:
            self.request_bodies.append(json.loads(request.content or b"{}"))
        except Exception:
            self.request_bodies.append({})
        if path.endswith("/responses"):
            queue = self._responses
        elif path.endswith("/chat/completions"):
            # Also hit by Groq, Together, Fireworks (Stainless clones) and
            # Mistral (its own SDK, but the same /v1/chat/completions path
            # and an openai-shaped response body) -- confirmed by inspection,
            # not assumed, so they share this queue instead of duplicating it.
            queue = self._chat
        elif path.endswith("/messages"):
            queue = self._messages
        elif path.endswith("/v2/chat"):
            queue = self._cohere
        elif path.endswith(":generateContent"):
            queue = self._gemini
        else:
            return httpx.Response(404, json={"error": f"unmocked path {path}"})
        if not queue:
            return httpx.Response(500, json={"error": f"script exhausted for {path}"})
        kind, payload = queue.pop(0)
        if kind == "json":
            return httpx.Response(200, json=payload)
        if kind == "error":
            status, message, etype = payload
            # Both OpenAI and Anthropic wrap the JSON error under "error".
            return httpx.Response(status, json={"error": {"message": message, "type": etype}})
        # SSE
        body = "".join(
            "event: " + e.get("type", "message") + "\ndata: " + json.dumps(e) + "\n\n"
            for e in payload
        ).encode()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


# -- Responses API body builders --------------------------------------------

def resp_message(text: str, *, id="resp_msg", model="gpt-4o-2024-08-06",
                 in_tok=10, out_tok=5) -> dict:
    return {
        "id": id, "object": "response", "created_at": 0, "model": model,
        "status": "completed",
        "output": [{"id": "msg_1", "type": "message", "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }


def resp_function_call(name: str, arguments: dict, *, call_id="call_1",
                       id="resp_fc", model="gpt-4o-2024-08-06",
                       in_tok=12, out_tok=8) -> dict:
    return {
        "id": id, "object": "response", "created_at": 0, "model": model,
        "status": "completed",
        "output": [{"id": "fc_1", "type": "function_call", "status": "completed",
                    "call_id": call_id, "name": name,
                    "arguments": json.dumps(arguments)}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }


# -- Chat Completions body builders -----------------------------------------

def chat_message(text: str, *, id="chatcmpl-1", model="gpt-4o-2024-08-06",
                 in_tok=10, out_tok=5) -> dict:
    return {
        "id": id, "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                  "total_tokens": in_tok + out_tok},
    }


def chat_tool_call(name: str, arguments: dict, *, call_id="call_1",
                   id="chatcmpl-tc", model="gpt-4o-2024-08-06",
                   in_tok=12, out_tok=8) -> dict:
    return {
        "id": id, "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "logprobs": None,
                     "message": {"role": "assistant", "content": None,
                                 "tool_calls": [{"id": call_id, "type": "function",
                                                 "function": {"name": name,
                                                              "arguments": json.dumps(arguments)}}]}}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                  "total_tokens": in_tok + out_tok},
    }


# -- Anthropic Messages API body builders -----------------------------------

def msg_text(text: str, *, id="msg_1", model="claude-sonnet-4-20250514",
             in_tok=10, out_tok=5) -> dict:
    return {
        "id": id, "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }


def msg_tool_use(name: str, tool_input: dict, *, tool_id="toolu_1",
                 id="msg_tu", model="claude-sonnet-4-20250514",
                 in_tok=12, out_tok=8) -> dict:
    return {
        "id": id, "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }


# -- Cohere v2 chat body builders --------------------------------------------

def cohere_message(text: str, *, id="chat-1", in_tok=5, out_tok=3) -> dict:
    return {
        "id": id,
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        "finish_reason": "COMPLETE",
        "usage": {"billed_units": {"input_tokens": in_tok, "output_tokens": out_tok},
                  "tokens": {"input_tokens": in_tok, "output_tokens": out_tok}},
    }


def cohere_tool_call(name: str, arguments: dict, *, call_id="call_1",
                     id="chat-tool-1", in_tok=15, out_tok=10) -> dict:
    return {
        "id": id,
        "message": {"role": "assistant", "content": [], "tool_plan": "checking",
                    "tool_calls": [{"id": call_id, "type": "function",
                                    "function": {"name": name,
                                                 "arguments": json.dumps(arguments)}}]},
        "finish_reason": "TOOL_CALL",
        "usage": {"billed_units": {"input_tokens": in_tok, "output_tokens": out_tok}},
    }


# -- Gemini generateContent body builders ------------------------------------

def gemini_message(text: str, *, model_version="gemini-2.0-flash",
                   in_tok=4, out_tok=3) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}], "role": "model"},
                        "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": in_tok, "candidatesTokenCount": out_tok,
                          "totalTokenCount": in_tok + out_tok},
        "modelVersion": model_version,
    }


def gemini_function_call(name: str, args: dict, *, model_version="gemini-2.0-flash",
                         in_tok=10, out_tok=5) -> dict:
    return {
        "candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": name, "args": args}}]},
            "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": in_tok, "candidatesTokenCount": out_tok,
                          "totalTokenCount": in_tok + out_tok},
        "modelVersion": model_version,
    }
