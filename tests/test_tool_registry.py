"""
Tests for tool_registry.py — tool definitions and executors.

Mocks safe_resolve, walk_repo, read_file, find_in_repo, and grep_pattern
so no filesystem or Ollama calls are made.
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'context-engine'))

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException
from pathlib import Path

from app.tool_registry import (
    ALL_TOOLS,
    DEFAULT_AGENT_TOOLS,
    ToolResult,
    execute_tool,
    get_tool_definitions,
    get_tool_metadata,
    _find_candidates,
    SCOPE_REPO_READ,
)
from app.agent_runner import _serialize_tool_result


# ── get_tool_definitions ────────────────────────────────────────────────────────

class TestGetToolDefinitions:
    def test_all_tools_returned_when_names_is_none(self):
        defs = get_tool_definitions(None)
        names = [d["function"]["name"] for d in defs]
        assert set(names) == set(ALL_TOOLS)

    def test_subset_returned_when_names_provided(self):
        defs = get_tool_definitions(["scan_directory", "read_file"])
        names = [d["function"]["name"] for d in defs]
        assert names == ["scan_directory", "read_file"]

    def test_unknown_names_silently_skipped(self):
        defs = get_tool_definitions(["scan_directory", "nonexistent_tool"])
        names = [d["function"]["name"] for d in defs]
        assert names == ["scan_directory"]

    def test_each_definition_has_required_fields(self):
        for d in get_tool_definitions():
            assert d["type"] == "function"
            fn = d["function"]
            assert "name" in fn
            assert "description" in fn
            assert "parameters" in fn

    def test_empty_list_returns_all_tools(self):
        assert get_tool_definitions([]) == get_tool_definitions(None)


# ── get_tool_metadata ──────────────────────────────────────────────────────────

def test_get_tool_metadata_known_tool():
    meta = get_tool_metadata("read_file")
    assert meta is not None
    assert SCOPE_REPO_READ in meta.scopes

def test_get_tool_metadata_unknown_returns_none():
    assert get_tool_metadata("nonexistent_tool") is None

def test_get_tool_metadata_update_plan_has_empty_scopes():
    meta = get_tool_metadata("update_plan")
    assert meta is not None
    assert meta.scopes == []


# ── execute_tool — unknown tool ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_execute_tool_unknown_returns_error():
    result = await execute_tool("nonexistent_tool", {})
    assert result.ok is False
    assert "unknown tool" in result.data
    assert "nonexistent_tool" in result.data
    assert result.error_type == "invalid_input"
    assert result.recovery_hint and "Available" in result.recovery_hint


# ── scope enforcement ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scope_denied_when_tool_scope_not_in_allowed():
    result = await execute_tool("read_file", {"file": "owner/repo/f.py"},
                                 allowed_scopes=["memory:read"])
    assert result.ok is False
    assert result.error_type == "scope_denied"
    assert "read_file" in result.data
    assert result.retryable is False

@pytest.mark.asyncio
async def test_scope_allowed_when_matching_scope_present():
    content = "line1\nline2\n"
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool("read_file", {"file": "owner/repo/f.py"},
                                     allowed_scopes=["repo:read"])
    assert result.ok is True

@pytest.mark.asyncio
async def test_update_plan_bypasses_scope_enforcement():
    """update_plan has empty scopes so it always runs regardless of allowed_scopes."""
    result = await execute_tool("update_plan",
                                 {"goal": "test goal", "steps": ["step one"]},
                                 allowed_scopes=["repo:read"])
    assert result.ok is True

@pytest.mark.asyncio
async def test_all_scopes_permitted_when_allowed_scopes_is_none():
    """allowed_scopes=None means no restriction."""
    content = "hello"
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool("read_file", {"file": "owner/repo/f.py"},
                                     allowed_scopes=None)
    assert result.ok is True


# ── scan_directory executor ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scan_directory_missing_path():
    result = await execute_tool("scan_directory", {})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "path" in result.data.lower()


@pytest.mark.asyncio
async def test_scan_directory_rejected_path():
    with patch("app.tool_registry.safe_resolve", side_effect=HTTPException(400, "path too broad")):
        result = await execute_tool("scan_directory", {"path": "."})
    assert result.ok is False
    assert result.error_type == "path_rejected"
    assert result.recovery_hint and "owner/repo/subdir" in result.recovery_hint


@pytest.mark.asyncio
async def test_scan_directory_returns_file_list():
    fake_files = [Path("/repos/owner/repo/app/main.py"), Path("/repos/owner/repo/app/config.py")]
    fake_base = MagicMock(spec=Path)
    fake_base.exists.return_value = True

    with patch("app.tool_registry.safe_resolve", return_value=fake_base), \
         patch("app.tool_registry.walk_repo", return_value=fake_files), \
         patch("app.tool_registry.rel_path", side_effect=lambda p: str(p).replace("/repos/", "")):
        result = await execute_tool("scan_directory", {"path": "owner/repo/app"})

    assert result.ok is True
    data = json.loads(result.data)
    assert data["count"] == 2
    assert "owner/repo/app/main.py" in data["files"]


@pytest.mark.asyncio
async def test_scan_directory_truncates_large_result():
    many_files = [Path(f"/repos/owner/repo/f{i}.py") for i in range(500)]
    fake_base = MagicMock(spec=Path)
    fake_base.exists.return_value = True

    with patch("app.tool_registry.safe_resolve", return_value=fake_base), \
         patch("app.tool_registry.walk_repo", return_value=many_files), \
         patch("app.tool_registry.rel_path", side_effect=lambda p: str(p).replace("/repos/", "")):
        result = await execute_tool("scan_directory", {"path": "owner/repo"})

    assert result.ok is True
    assert "truncated" in result.data


# ── find_in_code executor ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_find_in_code_missing_query():
    result = await execute_tool("find_in_code", {})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "query" in result.data.lower()


@pytest.mark.asyncio
async def test_find_in_code_no_matches():
    with patch("app.tool_registry.find_in_repo", return_value=[]):
        result = await execute_tool("find_in_code", {"query": "something rare"})
    assert result.ok is True
    assert "no matches" in result.data


@pytest.mark.asyncio
async def test_find_in_code_returns_formatted_matches():
    matches = [
        {"path": "owner/repo/app/main.py", "line_no": 42, "line": "def run_agent(task):"},
        {"path": "owner/repo/app/agent_runner.py", "line_no": 10, "line": "async def run_agent("},
    ]
    with patch("app.tool_registry.find_in_repo", return_value=matches):
        result = await execute_tool("find_in_code", {"query": "run_agent"})

    assert result.ok is True
    assert "owner/repo/app/main.py:42:" in result.data
    assert "def run_agent(task):" in result.data


@pytest.mark.asyncio
async def test_find_in_code_rejected_path():
    with patch("app.tool_registry.find_in_repo", side_effect=HTTPException(400, "path bad")):
        result = await execute_tool("find_in_code", {"query": "foo", "path": "."})
    assert result.ok is False
    assert result.error_type == "path_rejected"


# ── read_file executor ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_read_file_missing_file_arg():
    result = await execute_tool("read_file", {})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "file" in result.data.lower()


@pytest.mark.asyncio
async def test_read_file_rejected_path():
    with patch("app.tool_registry.safe_resolve", side_effect=HTTPException(400, "path traversal")):
        result = await execute_tool("read_file", {"file": "../../etc/passwd"})
    assert result.ok is False
    assert result.error_type == "path_rejected"
    assert result.recovery_hint and "owner/repo/path/to/file.py" in result.recovery_hint


@pytest.mark.asyncio
async def test_read_file_not_found():
    """File exists on disk but content is empty/unreadable -> not_found."""
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=None):
        result = await execute_tool("read_file", {"file": "owner/repo/missing.py"})
    assert result.ok is False
    assert result.error_type == "not_found"


@pytest.mark.asyncio
async def test_read_file_returns_content():
    content = "line1\nline2\nline3\n"
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool("read_file", {"file": "owner/repo/app.py"})
    assert result.ok is True
    assert "line1" in result.data
    assert "line2" in result.data


@pytest.mark.asyncio
async def test_read_file_offset_and_limit():
    content = "\n".join(f"line{i}" for i in range(1, 21))
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool("read_file", {"file": "owner/repo/app.py", "offset": 5, "limit": 3})
    assert result.ok is True
    lines = result.data.splitlines()
    assert lines[0] == "    5\tline5"
    assert lines[2] == "    7\tline7"
    assert lines[3].startswith("...[showing lines 5-7 of 20.")
    assert "grep this file" in lines[3]
    assert "offset=" not in lines[3]      # the model copies a given offset and pages on
    assert len(lines) == 4


@pytest.mark.asyncio
async def test_read_file_numbers_lines_and_stops_at_result_limit(monkeypatch):
    monkeypatch.setattr("app.tool_registry.config.AGENT_TOOL_RESULT_MAX_CHARS", 60)
    content = "\n".join(f"line{i}" for i in range(1, 50))
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool("read_file", {"file": "owner/repo/app.py"})

    lines = result.data.splitlines()
    assert lines[0] == "    1\tline1"
    assert lines[-1].startswith("...[showing lines 1-")
    shown = int(lines[-1].split("-", 1)[1].split(" ", 1)[0])
    assert len(lines) == shown + 1


@pytest.mark.asyncio
async def test_read_file_whole_small_file_has_no_footer():
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value="a\nb"):
        result = await execute_tool("read_file", {"file": "owner/repo/app.py"})

    assert result.data == "    1\ta\n    2\tb"


@pytest.mark.asyncio
async def test_read_file_cuts_a_single_oversized_line(monkeypatch):
    monkeypatch.setattr("app.tool_registry.config.AGENT_TOOL_RESULT_MAX_CHARS", 40)
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value="x" * 500 + "\nnext"):
        result = await execute_tool("read_file", {"file": "owner/repo/min.js"})

    first, footer = result.data.splitlines()
    assert first.endswith("...[line truncated]")
    assert "showing lines 1-1 of 2" in footer


@pytest.mark.asyncio
async def test_read_file_offset_beyond_eof_returns_recovery_hint():
    content = "\n".join(f"line{i}" for i in range(1, 4))
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry._read_file", return_value=content):
        result = await execute_tool(
            "read_file",
            {"file": "owner/repo/app.py", "offset": 2000, "limit": 20},
        )

    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert result.retryable is True
    assert "beyond EOF" in result.data
    assert result.recovery_hint and "offset between 1 and 3" in result.recovery_hint


# ── grep executor ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_grep_missing_pattern():
    result = await execute_tool("grep", {})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "pattern" in result.data.lower()


@pytest.mark.asyncio
async def test_grep_no_matches(tmp_path):
    with patch("app.tool_registry.safe_resolve", return_value=tmp_path), \
         patch("app.tool_registry.walk_repo", return_value=[Path("/repos/owner/repo/app.py")]), \
         patch("app.tool_registry._read_file", return_value="hello world"), \
         patch("app.tool_registry.grep_pattern", return_value=[]):
        result = await execute_tool("grep", {"pattern": "zzznomatch", "path": "owner/repo"})
    assert result.ok is True
    assert "no matches" in result.data


@pytest.mark.asyncio
async def test_grep_returns_formatted_hits(tmp_path, monkeypatch):
    monkeypatch.setattr("app.tool_registry.config.REPO_ROOT", tmp_path)
    with patch("app.tool_registry.safe_resolve", return_value=tmp_path), \
         patch("app.tool_registry.walk_repo", return_value=[Path("/repos/owner/repo/main.py")]), \
         patch("app.tool_registry._read_file", return_value="async def run_agent():"), \
         patch("app.tool_registry.grep_pattern", return_value=["async def run_agent():"]), \
         patch("app.tool_registry.rel_path", return_value="owner/repo/main.py"):
        result = await execute_tool("grep", {"pattern": "run_agent"})
    assert result.ok is True
    assert "owner/repo/main.py:" in result.data
    assert "async def run_agent" in result.data


@pytest.mark.asyncio
async def test_grep_rejected_path():
    with patch("app.tool_registry.safe_resolve", side_effect=HTTPException(400, "bad path")):
        result = await execute_tool("grep", {"pattern": "foo", "path": "owner/repo/bad"})
    assert result.ok is False
    assert result.error_type == "path_rejected"


# ── health_check executor ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_check_ok(tmp_path, monkeypatch):
    from app import config
    from app.inference import inference

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    with patch("app.tool_registry.inference.list_models", new_callable=AsyncMock,
               return_value=[inference.settings.fast_model]):
        result = await execute_tool("health_check", {})
    assert result.ok is True
    assert "health: ok" in result.data


@pytest.mark.asyncio
async def test_health_check_reports_a_missing_model():
    with patch("app.tool_registry.inference.list_models", new_callable=AsyncMock, return_value=[]):
        result = await execute_tool("health_check", {})
    assert result.ok is False
    assert result.error_type == "engine_down"
    assert "is not available" in result.data


def test_default_agent_tools_are_the_evidence_gathering_ones():
    assert set(ALL_TOOLS) - set(DEFAULT_AGENT_TOOLS) == {"health_check", "update_plan"}


# ── search_memory executor ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_search_memory_missing_query():
    result = await execute_tool("search_memory", {})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "query" in result.data.lower()


@pytest.mark.asyncio
async def test_search_memory_skips_embed_when_vector_unavailable():
    with patch("app.tool_registry.supabase_vector.is_available", new_callable=AsyncMock,
               return_value=False), \
         patch("app.tool_registry.inference.embed", new_callable=AsyncMock) as mock_embed:
        result = await execute_tool("search_memory", {"query": "route handlers"})
    assert result.ok is True
    assert "[no memory found" in result.data
    mock_embed.assert_not_called()


@pytest.mark.asyncio
async def test_search_memory_embed_failure():
    with patch("app.tool_registry.supabase_vector.is_available", new_callable=AsyncMock,
               return_value=True), \
         patch("app.tool_registry.inference.embed", new_callable=AsyncMock,
               side_effect=Exception("Ollama down")):
        result = await execute_tool("search_memory", {"query": "route handlers"})
    assert result.ok is False
    assert result.error_type == "engine_down"
    assert "Ollama down" in result.data


@pytest.mark.asyncio
async def test_search_memory_no_results():
    with patch("app.tool_registry.supabase_vector.is_available", new_callable=AsyncMock,
               return_value=True), \
         patch("app.tool_registry.inference.embed", new_callable=AsyncMock,
               return_value=[0.1] * 768), \
         patch("app.tool_registry.supabase_vector.search_memory", new_callable=AsyncMock,
               return_value=[]):
        result = await execute_tool("search_memory", {"query": "something never seen before"})
    assert result.ok is True
    assert "[no memory found" in result.data


@pytest.mark.asyncio
async def test_search_memory_returns_formatted_results():
    fake_results = [
        {"path": "artifact://agents/run/abc123", "chunk": "route handlers: /scan /find /context", "similarity": 0.87},
        {"path": "ryemyster/context-manager/context-engine/app/main.py", "chunk": "@app.post('/scan')", "similarity": 0.72},
    ]
    with patch("app.tool_registry.supabase_vector.is_available", new_callable=AsyncMock,
               return_value=True), \
         patch("app.tool_registry.inference.embed", new_callable=AsyncMock,
               return_value=[0.1] * 768), \
         patch("app.tool_registry.supabase_vector.search_memory", new_callable=AsyncMock,
               return_value=fake_results):
        result = await execute_tool("search_memory", {"query": "route handlers"})

    assert result.ok is True
    assert "[0.87]" in result.data
    assert "artifact://agents/run/abc123" in result.data
    assert "route handlers: /scan /find /context" in result.data
    assert "---" in result.data


@pytest.mark.asyncio
async def test_search_memory_limit_capped_at_10():
    captured = {}

    async def fake_search(embedding, limit, threshold):
        captured["limit"] = limit
        return []

    with patch("app.tool_registry.supabase_vector.is_available", new_callable=AsyncMock,
               return_value=True), \
         patch("app.tool_registry.inference.embed", new_callable=AsyncMock,
               return_value=[0.1] * 768), \
         patch("app.tool_registry.supabase_vector.search_memory", side_effect=fake_search):
        await execute_tool("search_memory", {"query": "test", "limit": 99})

    assert captured["limit"] == 10


# ── update_plan executor ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_update_plan_missing_goal():
    result = await execute_tool("update_plan", {"steps": ["step one"]})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "goal" in result.data


@pytest.mark.asyncio
async def test_update_plan_missing_steps():
    result = await execute_tool("update_plan", {"goal": "Find all routes"})
    assert result.ok is False
    assert result.error_type == "invalid_input"
    assert "steps" in result.data


@pytest.mark.asyncio
async def test_update_plan_valid_returns_json():
    result = await execute_tool("update_plan", {
        "goal": "Find all route handlers",
        "steps": ["search_memory", "scan_directory", "read_file"],
        "current_step": 1,
        "blockers": ["might be large file"],
    })
    assert result.ok is True
    plan = json.loads(result.data)
    assert plan["goal"] == "Find all route handlers"
    assert plan["steps"] == ["search_memory", "scan_directory", "read_file"]
    assert plan["current_step"] == 1
    assert plan["blockers"] == ["might be large file"]


@pytest.mark.asyncio
async def test_update_plan_defaults_current_step_and_blockers():
    result = await execute_tool("update_plan", {
        "goal": "Simple goal",
        "steps": ["step one"],
    })
    assert result.ok is True
    plan = json.loads(result.data)
    assert plan["current_step"] == 0
    assert plan["blockers"] == []


# ── Confirmation Request pattern ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scan_directory_nonexistent_path_returns_needs_confirmation():
    fake_resolved = MagicMock(spec=Path)
    fake_resolved.exists.return_value = False

    with patch("app.tool_registry.safe_resolve", return_value=fake_resolved), \
         patch("app.tool_registry._find_candidates",
               return_value=["owner/repo/app", "owner/repo/tests"]):
        result = await execute_tool("scan_directory", {"path": "owner/repo/nonexistent"})

    assert result.ok is False
    assert result.error_type == "needs_confirmation"
    assert result.retryable is True
    assert "owner/repo/app" in result.candidates


@pytest.mark.asyncio
async def test_read_file_nonexistent_returns_needs_confirmation():
    fake_resolved = MagicMock(spec=Path)
    fake_resolved.exists.return_value = False

    with patch("app.tool_registry.safe_resolve", return_value=fake_resolved), \
         patch("app.tool_registry._find_candidates",
               return_value=["owner/repo/main.py", "owner/repo/config.py"]):
        result = await execute_tool("read_file", {"file": "owner/repo/missing.py"})

    assert result.ok is False
    assert result.error_type == "needs_confirmation"
    assert result.retryable is True
    assert "owner/repo/main.py" in result.candidates


def test_serialize_tool_result_includes_candidates():
    result = ToolResult(
        ok=False,
        data="file not found: 'x.py'",
        error_type="needs_confirmation",
        retryable=True,
        recovery_hint="Nearby files: ...",
        candidates=["owner/repo/main.py", "owner/repo/config.py"],
    )
    serialized = _serialize_tool_result(result)
    assert "owner/repo/main.py" in serialized
    assert "Candidates:" in serialized


def test_serialize_tool_result_no_candidates_when_empty():
    result = ToolResult(ok=False, data="not found", error_type="not_found")
    serialized = _serialize_tool_result(result)
    assert "Candidates:" not in serialized


@pytest.mark.asyncio
async def test_scan_directory_on_a_file_lists_it_and_points_to_read_file():
    fake_path = MagicMock(spec=Path)
    fake_path.exists.return_value = True
    fake_path.is_file.return_value = True
    with patch("app.tool_registry.safe_resolve", return_value=fake_path), \
         patch("app.tool_registry.walk_repo", return_value=[fake_path]), \
         patch("app.tool_registry.rel_path", return_value="owner/repo/f.py"):
        result = await execute_tool("scan_directory", {"path": "owner/repo/f.py"})

    assert result.ok is True
    assert '"owner/repo/f.py"' in result.data
    assert "call read_file" in result.data


def test_find_candidates_prefers_same_name_elsewhere_in_repo(monkeypatch, tmp_path):
    from app import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    repo = tmp_path / "owner" / "repo"
    (repo / "engine" / "app").mkdir(parents=True)
    (repo / "engine" / "mcp_server.py").write_text("x")
    (repo / "engine" / "app" / "main.py").write_text("x")
    (repo / "engine" / "app" / "__pycache__").mkdir()
    (repo / "engine" / "app" / ".env").write_text("SECRET=1")

    candidates = _find_candidates(repo / "engine" / "app" / "mcp_server.py", is_file=True)

    assert candidates[0] == "owner/repo/engine/mcp_server.py"
    assert "owner/repo/engine/app/main.py" in candidates
    assert not any(c.endswith(("__pycache__", ".env")) for c in candidates)


# ── Large files: definitions first, then search ────────────────────────────────

@pytest.fixture
def repo(monkeypatch, tmp_path):
    from app import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    root = tmp_path / "owner" / "repo"
    (root / "engine" / "app").mkdir(parents=True)
    (root / "tests").mkdir()
    body = [f"def func_{n}():\n    value = {n}\n    return value\n" for n in range(200)]
    (root / "engine" / "app" / "big.py").write_text("\n".join(body))
    (root / "engine" / "app" / "small.py").write_text("def only():\n    return 1\n")
    (root / "engine" / "conftest.py").write_text("x = 1\n")
    (root / "tests" / "conftest.py").write_text("x = 2\n")
    return root


@pytest.mark.asyncio
async def test_first_read_of_a_large_file_lists_definitions(repo, monkeypatch):
    monkeypatch.setattr("app.tool_registry.config.AGENT_TOOL_RESULT_MAX_CHARS", 3000)
    path = "owner/repo/engine/app/big.py"

    first = await execute_tool("read_file", {"file": path})
    assert first.data.startswith("    1\tdef func_0")
    assert "definitions in this file" in first.data
    assert "5 func_1," in first.data
    assert "use grep" in first.data          # 200 names do not fit
    assert len(first.data) < 3000 + 500      # list counts against the limit; footers do not

    later = await execute_tool("read_file", {"file": path, "offset": 100})
    assert "definitions in this file" not in later.data
    assert "grep this file" in later.data


@pytest.mark.asyncio
async def test_small_file_is_returned_whole_without_a_definition_list(repo):
    result = await execute_tool("read_file", {"file": "owner/repo/engine/app/small.py"})
    assert result.data == "    1\tdef only():\n    2\t    return 1"


def test_outline_drops_nested_definitions_before_top_level_ones():
    from app.tool_registry import _outline

    lines = ["class Service:", "    def first(self):", "    def second(self):", "def main():"]
    assert _outline(lines, 200) == "1 Service, 2 first, 3 second, 4 main"
    assert _outline(lines, 20) == "1 Service, 4 main"
    assert _outline(["just text"], 200) == ""


@pytest.mark.asyncio
async def test_grep_on_one_file_reports_line_numbers_read_file_accepts(repo):
    path = "owner/repo/engine/app/big.py"
    hits = await execute_tool("grep", {"pattern": "def func_150", "path": path})
    assert hits.data == f"{path}:601: def func_150():"
    page = await execute_tool("read_file", {"file": path, "offset": 601, "limit": 1})
    assert page.data.startswith("  601\tdef func_150():")


# ── Wrong paths ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "arguments"), [
    ("read_file", {"file": "owner/repo/engine/small.py"}),
    ("grep", {"pattern": "only", "path": "owner/repo/engine/small.py"}),
    ("find_in_code", {"query": "only", "path": "owner/repo/engine/small.py"}),
    ("scan_directory", {"path": "owner/repo/engine/small.py"}),
])
async def test_wrong_path_with_one_match_is_corrected_and_says_so(repo, tool, arguments):
    result = await execute_tool(tool, arguments)
    assert result.ok is True
    assert result.corrected_path == "owner/repo/engine/app/small.py"
    assert result.data.startswith("Note: 'owner/repo/engine/small.py' does not exist.")
    assert "owner/repo/engine/app/small.py" in result.data


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "arguments"), [
    ("read_file", {"file": "owner/repo/engine/app/conftest.py"}),     # two files with this name
    ("read_file", {"file": "owner/repo/engine/app/nothing.py"}),      # none
    ("read_file", {"file": "owner/repo/engine/engine"}),              # the only match is a directory
    ("grep", {"pattern": "x", "path": "owner/repo/app/conftest.py"}),
    ("find_in_code", {"query": "x", "path": "owner/repo/app/conftest.py"}),
])
async def test_wrong_path_without_exactly_one_match_is_not_guessed(repo, tool, arguments):
    result = await execute_tool(tool, arguments)
    assert result.ok is False
    assert result.error_type == "needs_confirmation"
    assert result.corrected_path is None
    assert result.candidates


@pytest.mark.asyncio
async def test_path_correction_cannot_reach_secrets_or_leave_the_repository(repo, tmp_path):
    (repo / "engine" / "app" / ".env").write_text("SECRET=1")
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("SECRET=2")
    (repo / "engine" / "app" / "linked.py").symlink_to(outside)
    try:
        for file in ("owner/repo/engine/.env", "owner/repo/engine/linked.py", "owner/other/small.py"):
            result = await execute_tool("read_file", {"file": file})
            assert result.ok is False
            assert "SECRET" not in result.data
    finally:
        outside.unlink()
