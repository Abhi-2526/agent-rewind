"""patch_mcp(): record/replay Model Context Protocol ClientSession calls
against a fake `mcp` SDK ($0, no network).

Headline invariant: a CallToolResult(isError=True) is a NORMAL return value the
agent inspects, not an exception — it is recorded in the response body and
revived as CallToolResult(isError=True) on replay, never mapped to Event.error.
"""

from __future__ import annotations

import asyncio
import datetime
import sys
import types
import warnings

import pytest

import rewind
from rewind.integrations import patch_mcp, patched


# -- fake mcp SDK -----------------------------------------------------------


class TextContent:
    def __init__(self, text, type="text", annotations=None):
        self.type = type
        self.text = text
        self.annotations = annotations

    def model_dump(self):
        return {"type": self.type, "text": self.text, "annotations": self.annotations, "meta": None}

    @classmethod
    def model_validate(cls, d):
        return cls(text=d["text"], type=d.get("type", "text"), annotations=d.get("annotations"))


class CallToolResult:
    def __init__(self, content, isError=False, structuredContent=None, meta=None):
        self.content = content
        self.isError = isError
        self.structuredContent = structuredContent
        self.meta = meta

    def model_dump(self):
        return {"meta": self.meta, "structuredContent": self.structuredContent,
                "isError": self.isError,
                "content": [c.model_dump() if hasattr(c, "model_dump") else c for c in self.content]}

    @classmethod
    def model_validate(cls, d):
        content = [TextContent.model_validate(c) if isinstance(c, dict) and c.get("type") == "text" else c
                   for c in d.get("content", [])]
        return cls(content=content, isError=d.get("isError", False),
                   structuredContent=d.get("structuredContent"), meta=d.get("meta"))


class Tool:
    def __init__(self, name, description=None, inputSchema=None):
        self.name = name
        self.description = description
        self.inputSchema = inputSchema or {}

    def model_dump(self):
        return {"name": self.name, "description": self.description, "inputSchema": self.inputSchema}

    @classmethod
    def model_validate(cls, d):
        return cls(name=d["name"], description=d.get("description"), inputSchema=d.get("inputSchema"))


class ListToolsResult:
    def __init__(self, tools, nextCursor=None):
        self.tools = tools
        self.nextCursor = nextCursor

    def model_dump(self):
        return {"tools": [t.model_dump() for t in self.tools], "nextCursor": self.nextCursor}

    @classmethod
    def model_validate(cls, d):
        return cls(tools=[Tool.model_validate(t) for t in d.get("tools", [])], nextCursor=d.get("nextCursor"))


class TextResourceContents:
    def __init__(self, uri, text, mimeType=None):
        self.uri = uri
        self.text = text
        self.mimeType = mimeType

    def model_dump(self):
        return {"uri": self.uri, "text": self.text, "mimeType": self.mimeType}

    @classmethod
    def model_validate(cls, d):
        return cls(uri=d["uri"], text=d["text"], mimeType=d.get("mimeType"))


class ReadResourceResult:
    def __init__(self, contents):
        self.contents = contents

    def model_dump(self):
        return {"contents": [c.model_dump() for c in self.contents]}

    @classmethod
    def model_validate(cls, d):
        return cls(contents=[TextResourceContents.model_validate(c) for c in d.get("contents", [])])


class _AnyUrl:
    """Stand-in for pydantic AnyUrl: not a str, but str()-able."""

    def __init__(self, s):
        self._s = s

    def __str__(self):
        return self._s


@pytest.fixture
def fake_mcp(monkeypatch):
    mod = types.ModuleType("mcp")
    types_mod = types.ModuleType("mcp.types")
    for cls in (TextContent, CallToolResult, Tool, ListToolsResult, TextResourceContents, ReadResourceResult):
        setattr(types_mod, cls.__name__, cls)

    class ClientSession:
        tool_calls = 0
        reads = 0
        lists = 0

        async def call_tool(self, name, arguments=None, read_timeout_seconds=None, progress_callback=None):
            ClientSession.tool_calls += 1
            fail = bool(arguments and arguments.get("fail"))
            return CallToolResult(
                content=[TextContent("tool failed" if fail else f"ran {name}({arguments})")],
                isError=fail,
            )

        async def list_tools(self, cursor=None):
            ClientSession.lists += 1
            return ListToolsResult(tools=[Tool("search", "search the web", {"type": "object"})])

        async def read_resource(self, uri):
            ClientSession.reads += 1
            return ReadResourceResult(contents=[TextResourceContents(uri=str(uri), text="file body")])

    mod.ClientSession = ClientSession
    monkeypatch.setitem(sys.modules, "mcp", mod)
    monkeypatch.setitem(sys.modules, "mcp.types", types_mod)
    return mod


# -- call_tool --------------------------------------------------------------


def test_patch_mcp_call_tool_records_and_replays(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            out = asyncio.run(s.call_tool("search", {"q": "hi"}))
        assert out.content[0].text == "ran search({'q': 'hi'})"

        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].kind == "tool"
        assert tr.events[0].name == "mcp.call_tool"
        assert tr.events[0].request == {"name": "search", "arguments": {"q": "hi"}}

        before = ClientSession.tool_calls
        with rewind.replay(trace_path):
            out2 = asyncio.run(s.call_tool("search", {"q": "hi"}))
        assert out2.content[0].text == out.content[0].text
        assert ClientSession.tool_calls == before, "replay must be offline"
    finally:
        unpatch()


def test_patch_mcp_call_tool_revives_into_CallToolResult(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            asyncio.run(s.call_tool("t", {"a": 1}))
        with rewind.replay(trace_path):
            out = asyncio.run(s.call_tool("t", {"a": 1}))
        assert isinstance(out, CallToolResult)
        assert out.isError is False
        assert out.content[0].text == "ran t({'a': 1})"
    finally:
        unpatch()


def test_patch_mcp_iserror_result_roundtrips_as_response_not_exception(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            asyncio.run(s.call_tool("boom", {"fail": True}))
        tr = rewind.Trace.load(trace_path)
        assert tr.events[0].error is None, "isError is a normal result, not an Event.error"
        assert tr.events[0].response["isError"] is True

        with rewind.replay(trace_path):
            out = asyncio.run(s.call_tool("boom", {"fail": True}))  # must NOT raise
        assert isinstance(out, CallToolResult)
        assert out.isError is True
        assert out.content[0].text == "tool failed"
    finally:
        unpatch()


def test_patch_mcp_passthrough_without_session(fake_mcp):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        out = asyncio.run(s.call_tool("t", {"a": 1}))
        assert isinstance(out, CallToolResult)
        assert ClientSession.tool_calls == 1
    finally:
        unpatch()


def test_patch_mcp_positional_and_keyword_same_fingerprint(fake_mcp, tmp_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        p1, p2 = tmp_path / "a.rewind", tmp_path / "b.rewind"
        with rewind.record(p1):
            asyncio.run(s.call_tool("t", {"a": 1}))
        with rewind.record(p2):
            asyncio.run(s.call_tool(name="t", arguments={"a": 1}))
        e1 = rewind.Trace.load(p1).events[0]
        e2 = rewind.Trace.load(p2).events[0]
        assert e1.request == e2.request
        assert e1.fingerprint == e2.fingerprint
    finally:
        unpatch()


def test_patch_mcp_forwards_extra_kwargs_excluded_from_request(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with warnings.catch_warnings():
            warnings.simplefilter("error", rewind.LossySerializationWarning)
            with rewind.record(trace_path):
                asyncio.run(s.call_tool("t", {"a": 1}, read_timeout_seconds=datetime.timedelta(seconds=5)))
        req = rewind.Trace.load(trace_path).events[0].request
        assert req == {"name": "t", "arguments": {"a": 1}}
        assert "read_timeout_seconds" not in req
    finally:
        unpatch()


# -- read_resource (memory) & list_tools (tool) -----------------------------


def test_patch_mcp_read_resource_recorded_as_memory(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        uri = _AnyUrl("file:///doc.txt")
        with warnings.catch_warnings():
            warnings.simplefilter("error", rewind.LossySerializationWarning)
            with rewind.record(trace_path):
                asyncio.run(s.read_resource(uri))
        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.kind == "memory"
        assert ev.name == "mcp.read_resource"
        assert ev.request == {"uri": "file:///doc.txt"}

        before = ClientSession.reads
        with rewind.replay(trace_path):
            out = asyncio.run(s.read_resource(uri))
        assert out.contents[0].text == "file body"
        assert ClientSession.reads == before
    finally:
        unpatch()


def test_patch_mcp_list_tools_recorded_as_tool(fake_mcp, trace_path):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            asyncio.run(s.list_tools())
        ev = rewind.Trace.load(trace_path).events[0]
        assert ev.kind == "tool"
        assert ev.name == "mcp.list_tools"
        with rewind.replay(trace_path):
            out = asyncio.run(s.list_tools())
        assert out.tools[0].name == "search"
    finally:
        unpatch()


# -- lifecycle / refcount / registry ----------------------------------------


def test_patch_mcp_refcounted_overlapping_consumers(fake_mcp):
    ClientSession = fake_mcp.ClientSession
    u1 = patch_mcp()
    u2 = patch_mcp()
    try:
        u1()
        assert getattr(ClientSession.call_tool, "__rewind_patched__", False)
        u2()
        assert not getattr(ClientSession.call_tool, "__rewind_patched__", False)
    finally:
        u1()
        u2()


def test_patch_mcp_unpatch_restores_original(fake_mcp):
    ClientSession = fake_mcp.ClientSession
    orig_call, orig_list, orig_read = (
        ClientSession.call_tool, ClientSession.list_tools, ClientSession.read_resource,
    )
    unpatch = patch_mcp()
    unpatch()
    assert ClientSession.call_tool is orig_call
    assert ClientSession.list_tools is orig_list
    assert ClientSession.read_resource is orig_read


def test_patch_mcp_missing_sdk_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(ImportError, match="mcp"):
        patch_mcp()


def test_auto_patch_includes_and_default_skips_mcp(fake_mcp):
    ClientSession = fake_mcp.ClientSession
    with patched("mcp"):
        assert getattr(ClientSession.call_tool, "__rewind_patched__", False)
    assert not getattr(ClientSession.call_tool, "__rewind_patched__", False)
    assert "patch_mcp" in rewind.__all__


def test_patch_mcp_revives_to_dict_when_types_unimportable(fake_mcp, trace_path, monkeypatch):
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            asyncio.run(s.call_tool("t", {"a": 1}))
        monkeypatch.setitem(sys.modules, "mcp.types", None)  # unimportable at replay
        with rewind.replay(trace_path):
            out = asyncio.run(s.call_tool("t", {"a": 1}))
        assert isinstance(out, dict)  # best-effort: raw dict, not a crash
        assert out["isError"] is False
    finally:
        unpatch()


def test_patch_mcp_call_tool_accepts_positional_runtime_args(fake_mcp, trace_path):
    """read_timeout_seconds / progress_callback passed POSITIONALLY must be
    forwarded, not crash the call, and stay out of the recorded request."""
    ClientSession = fake_mcp.ClientSession
    unpatch = patch_mcp()
    try:
        s = ClientSession()
        with rewind.record(trace_path):
            out = asyncio.run(s.call_tool("t", {"a": 1}, datetime.timedelta(seconds=5)))
        assert isinstance(out, CallToolResult)
        req = rewind.Trace.load(trace_path).events[0].request
        assert req == {"name": "t", "arguments": {"a": 1}}
    finally:
        unpatch()
