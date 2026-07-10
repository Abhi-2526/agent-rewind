"""REAL Model Context Protocol usage under rewind's patch_mcp: an in-process
FastMCP server + a genuine ClientSession (in-memory transport, no network).
Record a tool call + list_tools, then replay with the server's tool CHANGED to
prove rewind serves the recording (never re-invokes the live tool).
"""
from __future__ import annotations
import sys, asyncio, warnings
warnings.simplefilter("ignore")

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session as connect

import rewind
from rewind.trace import Trace
from rewind.integrations import patch_mcp

# a global that flips the tool's answer -- if rewind ever re-runs the live tool
# on replay, the sentinel would surface.
ANSWER = {"val": 5}


def build_server() -> FastMCP:
    mcp = FastMCP("calc")

    @mcp.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return ANSWER["val"]

    return mcp


async def do_calls():
    async with connect(build_server()) as session:
        await session.initialize()
        tools = await session.list_tools()
        res = await session.call_tool("add", {"a": 2, "b": 3})
        text = res.content[0].text if res.content else None
        return [t.name for t in tools.tools], text


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mcp.rewind"
    fails = []
    unpatch = patch_mcp()
    try:
        ANSWER["val"] = 5
        with rewind.record(path):
            names, text = asyncio.run(do_calls())
        events = len(Trace.load(path).events)
        print(f"RECORD -> tools={names}, add=2+3 -> {text!r}; events={events}")
        if text != "5":
            fails.append(f"record tool result {text!r}")

        # Replay: the live tool now returns 999. rewind must serve the recorded 5.
        ANSWER["val"] = 999
        with rewind.replay(path):
            names2, text2 = asyncio.run(do_calls())
        print(f"REPLAY -> add=2+3 -> {text2!r} (live tool now returns 999; must be 5)")
        if text2 != "5":
            fails.append(f"replay served live tool, got {text2!r}")
        if names2 != names:
            fails.append("replay list_tools differs")
    finally:
        unpatch()
    print("RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
