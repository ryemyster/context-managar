#!/usr/bin/env python3
"""Persistent Streamable HTTP transport for the context-engine MCP adapter.

Tool names, descriptions, and argument schemas come from mcp_server.TOOLS; this
file only moves them over HTTP. Clients on protocol revision 2026-07-28 and
clients that still open with an initialize handshake are both served.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import Any

import uvicorn
from mcp.server.lowlevel import Server
from mcp_types import CallToolResult, ListToolsResult, TextContent, Tool

import mcp_server
from mcp_server import AdapterError, _call_tool


MCP_HOST = os.getenv("CONTEXT_ENGINE_MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("CONTEXT_ENGINE_MCP_PORT", "8089"))
# Clients drop a call that stays silent (Claude Code: 60 s to the first response,
# then 5 min without progress), and an investigation takes longer than that.
PROGRESS_INTERVAL_S = 15.0

INSTRUCTIONS = (
    "Context Engine is a junior engineer. Prefer "
    "investigate_codebase for repository investigation instead of manually "
    "chaining advanced retrieval tools. The existing REST agent owns planning, "
    "repository exploration, memory, verification, repair passes, and evidence. "
    "The senior engineer owns architecture decisions and all repository writes. "
    "Curated note storage is explicit through store_context_note only. "
    "Large outputs are written to artifacts; MCP returns references and summaries "
    "by default. Read artifacts selectively when additional detail is required."
)

_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in mcp_server.TOOLS}


def _argument_problem(name: str, arguments: dict[str, Any]) -> str | None:
    """Why this call cannot be forwarded, or None. The SDK does not check
    arguments, and REST ignores fields it does not know, so a misspelled
    argument would otherwise be dropped without a word."""
    schema = _SCHEMAS.get(name)
    if schema is None:
        return f"unknown tool: {name}"
    unknown = sorted(set(arguments) - set(schema["properties"]))
    if unknown:
        return f"unknown argument(s) for {name}: {', '.join(unknown)}. Valid: {', '.join(schema['properties'])}"
    missing = [key for key in schema["required"] if key not in arguments]
    if missing:
        return f"missing required argument(s) for {name}: {', '.join(missing)}"
    return None


def _error(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


async def list_tools(_ctx, _params) -> ListToolsResult:
    return ListToolsResult(tools=[Tool.model_validate(tool) for tool in mcp_server.TOOLS])


async def _report_progress(ctx, name: str) -> None:
    """Tell the client the call is alive until this task is cancelled."""
    elapsed = 0.0
    while True:
        await ctx.session.report_progress(elapsed, message=f"{name} running for {elapsed:.0f}s")
        await asyncio.sleep(PROGRESS_INTERVAL_S)
        elapsed += PROGRESS_INTERVAL_S


async def call_tool(ctx, params) -> CallToolResult:
    arguments = params.arguments or {}
    problem = _argument_problem(params.name, arguments)
    if problem:
        return _error(problem)
    progress = asyncio.create_task(_report_progress(ctx, params.name))
    try:
        result = await _call_tool(params.name, arguments)
    except AdapterError as exc:
        return _error(str(exc))
    finally:
        progress.cancel()
        # A client that went away must not turn a finished call into an error.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await progress
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(result, indent=2, sort_keys=True, default=str))],
        structured_content=result,
    )


server = Server(
    mcp_server.SERVER_NAME,
    version=mcp_server.SERVER_VERSION,
    instructions=INSTRUCTIONS,
    on_list_tools=list_tools,
    on_call_tool=call_tool,
)


def build_app():
    return server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=False,  # stream, so progress reaches the client during the call
        host=MCP_HOST,
    )


def startup_banner() -> str:
    """One line with the effective adapter settings, so the log shows which
    timeouts the launchd plist actually delivered."""
    return (
        f"context-engine MCP on http://{MCP_HOST}:{MCP_PORT}/mcp -> {mcp_server.ENGINE_BASE} "
        f"request_timeout={mcp_server.REQUEST_TIMEOUT:.0f}s "
        f"run_timeout={mcp_server.RUN_TIMEOUT:.0f}s "
        f"poll_interval={mcp_server.POLL_INTERVAL:g}s"
    )


if __name__ == "__main__":
    import sys

    print(startup_banner(), file=sys.stderr, flush=True)
    # Warnings only: request logging was mostly the dashboard's own probes.
    uvicorn.run(build_app(), host=MCP_HOST, port=MCP_PORT, log_level="warning")
