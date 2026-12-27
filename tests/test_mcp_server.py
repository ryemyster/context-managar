"""Tests for the thin MCP-to-REST context-engine adapter."""

import importlib.util
import json
import os

import httpx
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


_spec = importlib.util.spec_from_file_location(
    "mcp_server",
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "context-engine",
        "mcp_server.py",
    ),
)
mcp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp)


@pytest.mark.asyncio
async def test_initialize_prioritizes_delegation():
    response = await mcp.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )

    result = response["result"]
    assert result["protocolVersion"] == mcp.PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == "context-engine"
    assert "Prefer investigate_codebase" in result["instructions"]
    assert mcp.DELEGATION_RULE in result["instructions"]


@pytest.mark.asyncio
async def test_tools_list_has_primary_tools_first_and_advanced_tools_last():
    response = await mcp.handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )

    tools = response["result"]["tools"]
    names = [tool["name"] for tool in tools]
    assert names[:4] == [
        "investigate_codebase",
        "load_context",
        "review_diff",
        "audit_issue",
    ]
    assert names[4:] == [
        "scan_directory",
        "find_in_code",
        "summarize_file",
        "dependency_analysis",
        "vector_search",
        "store_context_note",
        "manage_notes",
        "close_runs",
        "route_analysis",
        "draft_file",
        "scaffold_files",
    ]
    assert "PRIMARY DELEGATION TOOL" in tools[0]["description"]
    assert mcp.DELEGATION_RULE in tools[0]["description"]
    assert "Large outputs are written to artifacts" in tools[0]["description"]
    assert "required_paths" in tools[0]["inputSchema"]["properties"]
    assert all(tool["inputSchema"]["additionalProperties"] is False for tool in tools)
    store_tool = next(tool for tool in tools if tool["name"] == "store_context_note")
    assert store_tool["annotations"]["readOnlyHint"] is False


@pytest.mark.asyncio
async def test_investigate_codebase_starts_and_polls_agent_run():
    responses = [
        {"run_id": "run-1", "status": "running"},
        {
            "run_id": "run-1",
            "status": "complete",
            "final_answer": "All agent endpoints are protected.",
            "tool_calls_made": [{"name": "grep"}],
            "verification": {"passed": True},
            "iterations": 3,
            "plan_state": {"goal": "Inspect auth"},
        },
    ]

    with (
        patch.object(
            mcp, "_request_json", new_callable=AsyncMock, side_effect=responses
        ) as request,
        patch.object(mcp.asyncio, "sleep", new_callable=AsyncMock),
    ):
        result = await mcp._call_tool(
            "investigate_codebase",
            {"task": "Determine whether auth protects all agent endpoints"},
        )

    assert result["verification"]["passed"] is True
    assert result["tool_calls_made"] == [{"name": "grep"}]
    assert request.await_args_list[0].args == ("POST", "/agents/run")
    assert request.await_args_list[1].args == (
        "GET",
        "/agents/run/status/run-1",
    )


@pytest.mark.asyncio
async def test_investigate_codebase_converts_path_allowed_scopes_to_task_constraints():
    responses = [
        {"run_id": "run-1", "status": "running"},
        {
            "run_id": "run-1",
            "status": "complete",
            "final_answer": "Done.",
            "tool_calls_made": [],
            "iterations": 1,
        },
    ]

    with (
        patch.object(
            mcp, "_request_json", new_callable=AsyncMock, side_effect=responses
        ) as request,
        patch.object(mcp.asyncio, "sleep", new_callable=AsyncMock),
    ):
        await mcp._call_tool(
            "investigate_codebase",
            {
                "task": "Inspect the app",
                "allowed_scopes": ["owner/repo/app", "owner/repo/tests"],
            },
        )

    payload = request.await_args_list[0].kwargs["payload"]
    assert payload["allowed_scopes"] == ["repo:read"]
    assert "Caller path constraints" in payload["task"]
    assert "owner/repo/app, owner/repo/tests" in payload["task"]


@pytest.mark.asyncio
async def test_audit_issue_starts_and_polls_auditor():
    responses = [
        {"run_id": "audit-1", "status": "running"},
        {"run_id": "audit-1", "status": "complete", "findings": [{"issue": 42}]},
    ]

    with (
        patch.object(
            mcp, "_request_json", new_callable=AsyncMock, side_effect=responses
        ) as request,
        patch.object(mcp.asyncio, "sleep", new_callable=AsyncMock),
    ):
        result = await mcp._call_tool(
            "audit_issue",
            {
                "task": "Audit issue 42",
                "repo": "ryemyster/context-manager",
                "paths": ["context-engine/app"],
            },
        )

    assert result["findings"] == [{"issue": 42}]
    assert request.await_args_list[0].args == (
        "POST",
        "/agents/issue-auditor/run",
    )
    assert request.await_args_list[1].args == (
        "GET",
        "/agents/issue-auditor/status/audit-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "endpoint"),
    [
        ("load_context", "/context"),
        ("review_diff", "/diff-summary"),
        ("scan_directory", "/scan"),
        ("find_in_code", "/find"),
        ("summarize_file", "/summarize"),
        ("dependency_analysis", "/dependencies"),
        ("vector_search", "/vector-search"),
        ("store_context_note", "/store-context-note"),
        ("manage_notes", "/notes"),
        ("close_runs", "/agents/run/close"),
        ("route_analysis", "/routes"),
        ("scaffold_files", "/scaffold"),
    ],
)
async def test_sync_tools_route_to_existing_rest_endpoints(tool, endpoint):
    with patch.object(
        mcp,
        "_request_json",
        new_callable=AsyncMock,
        return_value={"ok": True},
    ) as request:
        result = await mcp._call_tool(tool, {"value": "unchanged"})

    assert result == {"ok": True}
    request.assert_awaited_once_with(
        "POST",
        endpoint,
        payload={"value": "unchanged"},
        # A large diff takes several model calls, longer than an ordinary request.
        **({"timeout": mcp.RUN_TIMEOUT} if tool == "review_diff" else {}),
    )


@pytest.mark.asyncio
async def test_draft_file_maps_draft_mode_to_rest_mode():
    with patch.object(
        mcp,
        "_request_json",
        new_callable=AsyncMock,
        return_value={"file": "a.py", "mode": "create", "code": "print(1)"},
    ) as request:
        result = await mcp._call_tool(
            "draft_file",
            {"task": "Create file", "file": "a.py", "draft_mode": "create"},
        )

    assert result["mode"] == "create"
    request.assert_awaited_once_with(
        "POST",
        "/draft",
        payload={"task": "Create file", "file": "a.py", "mode": "create"},
    )


@pytest.mark.asyncio
async def test_auto_mode_returns_artifact_reference_for_large_result():
    payload = {
        "task": "Investigate",
        "files": ["src/auth.py"],
        "summary": "Found auth middleware.",
        "risks": [],
        "suggested_files": ["src/auth.py"],
        "vector_hits": [],
        "written_to": "/tmp/context-bundle.md",
    }
    with (
        patch.object(mcp, "MCP_INLINE_LIMIT", 10),
        patch.object(
            mcp,
            "_request_json",
            new_callable=AsyncMock,
            return_value=payload,
        ),
        patch.object(
            mcp.artifact_store,
            "write_record",
            return_value={
                "event_id": "mcp-load-1",
                "record": "/tmp/records/mcp-load-1.json",
                "markdown": None,
                "event_log": "/tmp/events.jsonl",
            },
        ) as write_record,
    ):
        result = await mcp._call_tool("load_context", {"task": "Investigate"})

    assert result["artifact_id"] == "mcp-load-1"
    assert result["artifact_path"] == "/tmp/context-bundle.md"
    assert result["artifact_type"] == "context_bundle"
    assert result["token_estimate"] > 0
    assert "Found auth middleware" in result["summary"]
    write_record.assert_called_once()


@pytest.mark.asyncio
async def test_investigate_reference_summary_marks_inconclusive_run():
    payload = {
        "status": "max_iterations",
        "stopped_reason": "max_iterations",
        "final_answer": "[agent completed 8 iterations and 4 tool calls without a conclusive answer]",
        "tool_calls_made": [{"name": "read_file"} for _ in range(4)],
        "artifacts": {"event_id": "agents-run-1", "markdown": "/tmp/agent.md"},
    }
    with patch.object(
        mcp.artifact_store,
        "write_record",
        return_value={
            "event_id": "mcp-investigate-1",
            "record": "/tmp/records/mcp-investigate-1.json",
            "markdown": None,
            "event_log": "/tmp/events.jsonl",
        },
    ):
        result = mcp._reference_response("investigate_codebase", {"task": "Inspect"}, payload)

    assert result["artifact_id"] == "agents-run-1"
    assert result["artifact_path"] == "/tmp/agent.md"
    assert result["summary"].startswith("Agent run inconclusive (max_iterations); 4 tool calls.")


@pytest.mark.asyncio
async def test_investigate_reference_summary_marks_partial_run_with_evidence():
    payload = {
        "status": "max_iterations",
        "stopped_reason": "max_iterations",
        "final_answer": (
            "Partial answer from tool evidence: the agent reached the 3-iteration "
            "limit before model synthesis completed, but it did gather evidence."
        ),
        "tool_calls_made": [{"name": "scan_directory"}, {"name": "grep"}],
        "artifacts": {"event_id": "agents-run-2", "markdown": "/tmp/agent.md"},
    }
    with patch.object(
        mcp.artifact_store,
        "write_record",
        return_value={
            "event_id": "mcp-investigate-2",
            "record": "/tmp/records/mcp-investigate-2.json",
            "markdown": None,
            "event_log": "/tmp/events.jsonl",
        },
    ):
        result = mcp._reference_response("investigate_codebase", {"task": "Inspect"}, payload)

    assert result["summary"].startswith("Agent run partial (max_iterations); 2 tool calls.")
    assert "Partial answer from tool evidence" in result["summary"]


@pytest.mark.asyncio
async def test_investigate_reference_summary_keeps_verified_answer_readable(monkeypatch):
    monkeypatch.setattr(mcp, "MCP_INLINE_LIMIT", 1000)
    answer = "In factory.py:\n- ollama maps to OllamaProvider (lines 9-10)\n" + "- detail " * 40
    payload = {
        "status": "verified",
        "stopped_reason": "final_answer",
        "verification": {"passed": True},
        "final_answer": answer,
        "tool_calls_made": [{"name": "read_file"}],
        "artifacts": {"event_id": "agents-run-3", "markdown": "/tmp/agent.md"},
    }
    with patch.object(mcp.artifact_store, "write_record", return_value={
        "event_id": "mcp-investigate-3", "record": "/tmp/r.json", "markdown": None, "event_log": "/tmp/e.jsonl",
    }):
        result = mcp._reference_response("investigate_codebase", {"task": "Inspect"}, payload)

    assert result["summary"] == "Agent run verified; 1 tool calls.\n" + answer.strip()

    payload["final_answer"] = "x" * 1500
    with patch.object(mcp.artifact_store, "write_record", return_value={
        "event_id": "mcp-investigate-4", "record": "/tmp/r.json", "markdown": None, "event_log": "/tmp/e.jsonl",
    }):
        result = mcp._reference_response("investigate_codebase", {"task": "Inspect"}, payload)

    assert result["summary"].endswith("[truncated; full answer at artifact_path]")
    assert len(result["summary"]) < 1100


@pytest.mark.asyncio
async def test_inline_mode_preserves_full_large_result():
    payload = {"summary": "x" * 2000, "written_to": "/tmp/context-bundle.md"}
    with (
        patch.object(mcp, "MCP_INLINE_LIMIT", 10),
        patch.object(
            mcp,
            "_request_json",
            new_callable=AsyncMock,
            return_value=payload,
        ),
        patch.object(mcp.artifact_store, "write_record") as write_record,
    ):
        result = await mcp._call_tool(
            "load_context",
            {"task": "Investigate", "mode": "inline"},
        )

    assert result == payload
    write_record.assert_not_called()


@pytest.mark.asyncio
async def test_summary_mode_forces_reference_even_when_small():
    payload = {"path": "src", "internal": [], "external": [], "graph": {}}
    with (
        patch.object(
            mcp,
            "_request_json",
            new_callable=AsyncMock,
            return_value=payload,
        ),
        patch.object(
            mcp.artifact_store,
            "write_record",
            return_value={
                "event_id": "mcp-deps-1",
                "record": "/tmp/records/mcp-deps-1.json",
                "markdown": None,
                "event_log": "/tmp/events.jsonl",
            },
        ),
    ):
        result = await mcp._call_tool(
            "dependency_analysis",
            {"path": "src", "mode": "summary"},
        )

    assert result["artifact_id"] == "mcp-deps-1"
    assert result["artifact_type"] == "dependency_graph"


@pytest.mark.asyncio
async def test_context_safe_mode_forwards_to_rest_and_returns_reference():
    payload = {
        "results": [{"path": "owner/repo/app.py", "summary": "small"}],
        "metadata": {"detail_level": "summary", "result_count": 1},
    }
    with (
        patch.object(
            mcp,
            "_request_json",
            new_callable=AsyncMock,
            return_value=payload,
        ) as request,
        patch.object(
            mcp.artifact_store,
            "write_record",
            return_value={
                "event_id": "mcp-find-1",
                "record": "/tmp/records/mcp-find-1.json",
                "markdown": None,
                "event_log": "/tmp/events.jsonl",
            },
        ),
    ):
        result = await mcp._call_tool(
            "find_in_code",
            {"query": "auth", "path": "owner/repo", "mode": "context_safe"},
        )

    request.assert_awaited_once_with(
        "POST",
        "/find",
        payload={"query": "auth", "path": "owner/repo", "mode": "context_safe"},
    )
    assert result["artifact_type"] == "find_in_code"
    assert result["metadata"]["mode"] == "summary"


@pytest.mark.asyncio
async def test_tools_call_returns_json_text_content():
    payload = {
        "final_answer": "Evidence-based answer",
        "tool_calls_made": [],
        "verification": {"passed": True},
        "iterations": 1,
        "plan_state": {},
    }
    with patch.object(
        mcp, "_call_tool", new_callable=AsyncMock, return_value=payload
    ):
        response = await mcp.handle(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "investigate_codebase",
                    "arguments": {"task": "Investigate"},
                },
            }
        )

    result = response["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == payload


@pytest.mark.asyncio
async def test_tools_call_adapter_error_sets_is_error():
    with patch.object(
        mcp,
        "_call_tool",
        new_callable=AsyncMock,
        side_effect=mcp.AdapterError("engine unavailable"),
    ):
        response = await mcp.handle(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "load_context", "arguments": {"task": "x"}},
            }
        )

    assert response["result"]["isError"] is True
    assert response["result"]["content"][0]["text"] == "engine unavailable"


@pytest.mark.asyncio
async def test_tools_call_rejects_unknown_tool():
    response = await mcp.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "read_file", "arguments": {}},
        }
    )

    assert response["error"]["code"] == -32602
    assert "unknown tool" in response["error"]["message"]


@pytest.mark.asyncio
async def test_request_json_uses_api_key_and_returns_dict():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"ok": True}

    with (
        patch.object(mcp, "ENGINE_API_KEY", "secret"),
        patch("httpx.AsyncClient") as client_cls,
    ):
        client = AsyncMock()
        client.request.return_value = response
        client_cls.return_value.__aenter__.return_value = client

        result = await mcp._request_json("POST", "/context", payload={"task": "x"})

    assert result == {"ok": True}
    assert client_cls.call_args.kwargs["headers"]["X-API-Key"] == "secret"
    client.request.assert_awaited_once_with(
        "POST",
        "/context",
        json={"task": "x"},
    )


@pytest.mark.asyncio
async def test_request_json_converts_http_error_to_adapter_error():
    with patch("httpx.AsyncClient") as client_cls:
        client = AsyncMock()
        client.request.side_effect = httpx.ConnectError("refused")
        client_cls.return_value.__aenter__.return_value = client

        with pytest.raises(mcp.AdapterError, match="unreachable"):
            await mcp._request_json("GET", "/healthcheck")


@pytest.mark.asyncio
async def test_ping_notification_and_unknown_method():
    ping = await mcp.handle({"jsonrpc": "2.0", "id": 6, "method": "ping"})
    notification = await mcp.handle(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    unknown = await mcp.handle(
        {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"}
    )

    assert ping["result"] == {}
    assert notification is None
    assert unknown["error"]["code"] == -32601


def test_close_runs_is_marked_destructive_and_takes_exact_ids():
    tool = next(tool for tool in mcp.TOOLS if tool["name"] == "close_runs")
    assert tool["annotations"]["destructiveHint"] is True and tool["annotations"]["readOnlyHint"] is False
    item = tool["inputSchema"]["properties"]["runs"]["items"]
    assert item["properties"]["run_id"]["pattern"] == "^agents-run-[0-9a-f]{16}$"
    assert "close_runs" in mcp.DELEGATION_RULE
