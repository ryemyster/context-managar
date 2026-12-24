"""Tests for the persistent Streamable HTTP MCP entrypoint.

Needs the MCP SDK (context-engine/.mcp-venv); skipped in the REST venv.
"""

import asyncio
import importlib.util
import json
import os
import sys

import httpx
import pytest
from unittest.mock import AsyncMock, patch


pytest.importorskip("mcp_types")

CONTEXT_ENGINE_DIR = os.path.join(os.path.dirname(__file__), "..", "context-engine")
sys.path.insert(0, CONTEXT_ENGINE_DIR)

_spec = importlib.util.spec_from_file_location(
    "mcp_http_server", os.path.join(CONTEXT_ENGINE_DIR, "mcp_http_server.py")
)
mcp_http = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_http)

import mcp_server  # noqa: E402

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def messages(response: httpx.Response) -> list[dict]:
    """JSON-RPC messages from a streamed (or plain JSON) response, in order."""
    if response.headers["content-type"].startswith("application/json"):
        return [response.json()]
    return [
        json.loads(line.removeprefix("data:"))
        for line in response.text.splitlines()
        if line.startswith("data:") and line.removeprefix("data:").strip()
    ]


async def rpc(method: str, params: dict | None = None) -> dict:
    """One JSON-RPC request through the real HTTP app."""
    app = mcp_http.build_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8089") as client:
            response = await client.post(
                "/mcp",
                headers=HEADERS,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
            )
    assert response.status_code == 200, response.text
    return messages(response)[-1]


def call(name: str, arguments: dict):
    return rpc("tools/call", {"name": name, "arguments": arguments})


@pytest.mark.asyncio
async def test_initialize_handshake_is_still_served():
    result = (await rpc("initialize", {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    }))["result"]

    assert result["serverInfo"]["name"] == "context-engine"
    assert "Prefer investigate_codebase" in result["instructions"]
    assert mcp_server.DELEGATION_RULE in result["instructions"]


@pytest.mark.asyncio
async def test_listed_tools_are_exactly_the_adapter_schemas():
    tools = (await rpc("tools/list"))["result"]["tools"]

    assert [tool["name"] for tool in tools] == [tool["name"] for tool in mcp_server.TOOLS]
    for listed, source in zip(tools, mcp_server.TOOLS):
        assert listed["inputSchema"] == source["inputSchema"]
        assert listed["annotations"] == source["annotations"]


@pytest.mark.asyncio
async def test_every_argument_reaches_the_adapter():
    arguments = {"task": "Inspect auth", "required_paths": ["owner/repo/auth.py"], "max_iterations": 7}
    expected = {"final_answer": "done", "verification": {"passed": True}}
    with patch.object(mcp_http, "_call_tool", new_callable=AsyncMock, return_value=expected) as adapter:
        result = (await call("investigate_codebase", arguments))["result"]

    adapter.assert_awaited_once_with("investigate_codebase", arguments)
    assert result["structuredContent"] == expected
    assert json.loads(result["content"][0]["text"]) == expected
    assert not result.get("isError")


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments", "message"), [
    ("investigate_codebase", {"task": "x", "require_paths": []}, "unknown argument(s)"),
    ("find_in_code", {"path": "owner/repo"}, "missing required argument(s) for find_in_code: query"),
    ("read_file", {}, "unknown tool"),
])
async def test_bad_calls_are_explained_not_forwarded(name, arguments, message):
    with patch.object(mcp_http, "_call_tool", new_callable=AsyncMock) as adapter:
        result = (await call(name, arguments))["result"]

    adapter.assert_not_awaited()
    assert result["isError"] is True
    assert message in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_adapter_errors_become_tool_failures():
    with patch.object(mcp_http, "_call_tool", new_callable=AsyncMock,
                      side_effect=mcp_http.AdapterError("REST unavailable")):
        result = (await call("scan_directory", {"path": "owner/repo/src"}))["result"]

    assert result["isError"] is True
    assert result["content"][0]["text"] == "REST unavailable"


@pytest.mark.asyncio
async def test_long_calls_report_progress_before_the_result(monkeypatch):
    monkeypatch.setattr(mcp_http, "PROGRESS_INTERVAL_S", 0.02)

    async def slow(name, arguments):
        await asyncio.sleep(0.1)
        return {"ok": True}

    monkeypatch.setattr(mcp_http, "_call_tool", slow)
    app = mcp_http.build_app()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8089"
        ) as client:
            response = await client.post("/mcp", headers=HEADERS, json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "review_diff", "arguments": {"diff": "x"}, "_meta": {"progressToken": "t"}},
            })

    *progress, result = messages(response)
    assert len(progress) >= 2
    assert all(m["method"] == "notifications/progress" for m in progress)
    assert result["result"]["structuredContent"] == {"ok": True}


def test_startup_banner_reports_effective_timeouts(monkeypatch):
    monkeypatch.setattr(mcp_server, "REQUEST_TIMEOUT", 360.0)
    monkeypatch.setattr(mcp_server, "RUN_TIMEOUT", 1320.0)
    monkeypatch.setattr(mcp_server, "POLL_INTERVAL", 3.0)

    banner = mcp_http.startup_banner()

    assert "request_timeout=360s" in banner
    assert "run_timeout=1320s" in banner
    assert "poll_interval=3s" in banner


@pytest.mark.parametrize("agent, expected", [
    ("claude-code/2.1.358 (cli)", "claude-code"),
    ("Codex CLI/0.50", "Codex CLI"),
    ("", ""),
    ("<script>", ""),
])
def test_client_name_comes_from_the_user_agent(agent, expected):
    from types import SimpleNamespace

    ctx = SimpleNamespace(request=SimpleNamespace(headers={"user-agent": agent}))
    assert mcp_http._client_name(ctx) == expected
    assert mcp_http._client_name(SimpleNamespace(request=None)) == ""


def test_engine_requests_say_they_came_through_mcp():
    assert mcp_server._headers()["X-Context-Source"] == "mcp"
    assert "X-Context-Client" not in mcp_server._headers()
    token = mcp_server.client_name.set("claude-code")
    try:
        assert mcp_server._headers()["X-Context-Client"] == "claude-code"
    finally:
        mcp_server.client_name.reset(token)
