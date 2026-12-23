"""
Tests for agent_runner.py — agentic loop logic.

Mocks chat_with_tools and execute_tool so the loop logic is tested
without hitting Ollama or the filesystem.
"""

import pytest
import sys
import os
import asyncio

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'context-engine'))

from unittest.mock import AsyncMock, patch
from app import config
from app.agent_runner import (
    _build_repair_prompt,
    _build_system_prompt,
    _coerce_arguments,
    _evidence_coverage,
    _looks_like_tool_intent_answer,
    _normalize_tool_arguments,
    _recover_text_tool_calls,
    _through_last_tool_result,
    _verify_answer,
    run_agent,
)
from app.tool_registry import ToolResult


# ── _coerce_arguments ──────────────────────────────────────────────────────────

class TestCoerceArguments:
    def test_dict_passthrough(self):
        d = {"path": "owner/repo/app", "query": "foo"}
        assert _coerce_arguments(d) == d

    def test_json_string_decoded(self):
        raw = '{"path": "owner/repo/app"}'
        assert _coerce_arguments(raw) == {"path": "owner/repo/app"}

    def test_double_encoded_json_string(self):
        import json
        inner = json.dumps({"key": "val"})
        outer = json.dumps(inner)
        parsed_outer = json.loads(outer)
        assert _coerce_arguments(parsed_outer) == {"key": "val"}

    def test_invalid_json_string_returns_empty(self):
        assert _coerce_arguments("not-json{{{") == {}

    def test_non_dict_json_returns_empty(self):
        assert _coerce_arguments("[1, 2, 3]") == {}

    def test_none_returns_empty(self):
        assert _coerce_arguments(None) == {}

    def test_integer_returns_empty(self):
        assert _coerce_arguments(42) == {}


def test_build_system_prompt_mentions_only_enabled_tools():
    tool_defs = [
        {"type": "function", "function": {"name": "update_plan"}},
        {"type": "function", "function": {"name": "read_file"}},
    ]

    prompt = _build_system_prompt(tool_defs)

    assert "read_file" in prompt
    assert "low iteration budget" in prompt
    assert "call read_file directly" in prompt
    assert "search_memory" not in prompt
    assert "scan_directory" not in prompt


def test_recover_text_tool_call_from_fenced_json():
    content = (
        "```json\n"
        '{"name":"read_file","arguments":{"file":"owner/repo/app.py"}}'
        "\n```"
    )

    calls = _recover_text_tool_calls(content, {"read_file"})

    assert calls == [{
        "function": {
            "name": "read_file",
            "arguments": {"file": "owner/repo/app.py"},
        },
    }]


def test_normalize_tool_arguments_relativizes_repo_paths():
    absolute = str(config.REPO_ROOT / "owner/repo/app.py")

    normalized = _normalize_tool_arguments({"file": absolute, "limit": 20})

    assert normalized == {"file": "owner/repo/app.py", "limit": 20}


def test_normalize_tool_arguments_leaves_external_path_for_rejection():
    normalized = _normalize_tool_arguments({"file": "/etc/passwd"})

    assert normalized == {"file": "/etc/passwd"}


def test_tool_intent_answer_detection():
    assert _looks_like_tool_intent_answer("We need to read rest of file.")
    assert _looks_like_tool_intent_answer("Let's read beyond truncation.")
    assert not _looks_like_tool_intent_answer("AGENT_MAX_ITERATIONS is defined in app/config.py.")


def test_evidence_coverage_requires_successful_exact_file_reads():
    coverage = _evidence_coverage(
        ["owner/repo/app/a.py", "owner/repo/app/b.py"],
        [
            {
                "name": "read_file",
                "arguments": {"file": "owner/repo/app/a.py"},
                "result": "source contents",
            },
            {
                "name": "read_file",
                "arguments": {"file": "owner/repo/app/b.py"},
                "result": "[not_found, retryable=False] missing",
            },
        ],
    )

    assert coverage["complete"] is False
    assert coverage["inspected_paths"] == ["owner/repo/app/a.py"]
    assert coverage["missing_paths"] == ["owner/repo/app/b.py"]


# ── run_agent — stop conditions ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_agent_stops_on_final_answer():
    """When model returns content with no tool_calls, loop stops with final_answer."""
    mock_message = {"role": "assistant", "content": "The answer is 42.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.return_value = mock_message

        result = await run_agent("What is the answer?", max_iterations=5)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "The answer is 42."
    assert result.iterations == 1
    assert result.tool_calls_made == []


@pytest.mark.asyncio
async def test_run_agent_calls_tool_and_continues():
    """When model returns tool_calls, they are executed and loop continues."""
    tool_call_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "health_check", "arguments": {}}}],
    }
    final_msg = {"role": "assistant", "content": "Engine is healthy.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.side_effect = [tool_call_msg, final_msg]
        mock_exec.return_value = ToolResult(ok=True, data="health: ok (HTTP 200)")

        result = await run_agent("Check health", max_iterations=5)

    assert result.stopped_reason == "final_answer"
    assert result.iterations == 2
    assert len(result.tool_calls_made) == 1
    assert result.tool_calls_made[0]["name"] == "health_check"
    mock_exec.assert_called_once_with("health_check", {}, allowed_scopes=None)
    assert result.memory_context_used is False
    assert result.memory_hits == 0


@pytest.mark.asyncio
async def test_run_agent_uses_structured_selector_then_finishes_from_evidence():
    """The structured action selector moves from tool evidence to a final answer."""
    tool_defs = [{
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }]
    selected = {
        "function": {
            "name": "read_file",
            "arguments": {"file": "owner/repo/app.py"},
        },
    }
    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, {"finish": True}]) as mock_select, \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "The title is Context Engine."}) as mock_answer, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_exec.return_value = ToolResult(ok=True, data='app = FastAPI(title="Context Engine")')

        result = await run_agent("Inspect owner/repo/app.py", tools=["read_file"], max_iterations=3)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "The title is Context Engine."
    assert result.iterations == 2
    assert result.tool_calls_made[0]["name"] == "read_file"
    assert mock_select.await_count == 2
    mock_answer.assert_awaited_once()
    mock_chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_agent_finish_falls_back_to_native_when_synthesis_is_tool_intent():
    """A finish whose synthesis only describes more work is not a final answer."""
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    selected = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/README.md"}}}
    native_final = {"role": "assistant", "content": "The README starts with # context-engine.", "tool_calls": []}

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, {"finish": True}]), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "We need to read rest of file."}), \
         patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock,
               return_value=native_final) as mock_chat, \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="# context-engine")), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        result = await run_agent("Read README", tools=["read_file"], max_iterations=3)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "The README starts with # context-engine."
    mock_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_agent_verifier_sees_full_tool_result_but_response_does_not():
    """The 300-char preview is for the response; the verifier gets the stored evidence."""
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    body = "x" * 1000 + "\nraise ValueError('Unsupported inference provider')"
    selected = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/factory.py"}}}
    captured = []

    async def capture_verify(prompt, timeout=None):
        captured.append(prompt)
        return {"passed": True, "rationale": "ok", "unsupported_claims": [], "evidence_gap": False}

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, {"finish": True}]), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "Unknown names raise ValueError."}), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data=body)), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner.inference.verify_agent_answer", side_effect=capture_verify):
        result = await run_agent("What happens for unknown names?", tools=["read_file"], max_iterations=3)

    assert result.verification["passed"] is True
    assert "raise ValueError('Unsupported inference provider')" in captured[0]
    assert "called read_file" in captured[0] and "owner/repo/factory.py" in captured[0]
    assert "FINAL ANSWER:\nUnknown names raise ValueError." in captured[0]
    assert "evidence" not in result.tool_calls_made[0]
    assert len(result.tool_calls_made[0]["result"]) == 300


@pytest.mark.asyncio
async def test_run_agent_reprompts_when_structured_selector_fails():
    """The evidence gate remains active if both tool-call mechanisms fail."""
    tool_defs = [{
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }]
    prose = {"role": "assistant", "content": "I should read the file.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock,
               return_value=prose), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               return_value={"error": "selection failed"}), \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""):
        result = await run_agent("Inspect owner/repo/app.py", tools=["read_file"], max_iterations=1)

    assert result.stopped_reason == "max_iterations"
    assert result.tool_calls_made == []
    assert any(
        "No tool has returned evidence yet" in message.get("content", "")
        for message in result.message_history
    )


@pytest.mark.asyncio
async def test_run_agent_synthesizes_after_duplicate_successful_tool():
    tool_defs = [{
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }]
    selected = {
        "function": {
            "name": "read_file",
            "arguments": {"file": "owner/repo/app.py"},
        },
    }

    with patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, selected]), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "The title is Context Engine."}) as mock_answer, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data='title="Context Engine"')), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        result = await run_agent("Inspect owner/repo/app.py", tools=["read_file"], max_iterations=3)

    assert result.stopped_reason == "final_answer"
    assert result.iterations == 2
    assert len(result.tool_calls_made) == 1
    mock_answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_agent_executes_text_encoded_tool_call():
    """Fenced JSON tool calls are recovered and executed."""
    tool_defs = [{
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }]
    encoded = {
        "role": "assistant",
        "content": (
            '```json\n{"name":"read_file","arguments":'
            '{"file":"owner/repo/app.py"}}\n```'
        ),
        "tool_calls": [],
    }
    final = {"role": "assistant", "content": "The title is Context Engine.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.side_effect = [encoded, final]
        mock_exec.return_value = ToolResult(ok=True, data='app = FastAPI(title="Context Engine")')

        result = await run_agent("Inspect owner/repo/app.py", tools=["read_file"], max_iterations=2)

    assert result.stopped_reason == "final_answer"
    assert result.tool_calls_made[0]["arguments"]["file"] == "owner/repo/app.py"


@pytest.mark.asyncio
async def test_run_agent_preflight_skipped_when_search_memory_not_in_tools():
    """When tools list excludes search_memory, preflight is not called."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value="some memory") as mock_preflight:
        mock_chat.return_value = final_msg
        result = await run_agent("Scan code", tools=["scan_directory", "read_file"], max_iterations=1)

    mock_preflight.assert_not_called()
    assert result.memory_context_used is False


@pytest.mark.asyncio
async def test_run_agent_filters_tools_denied_by_allowed_scopes():
    """Denied scoped tools should not be advertised to the model."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]) as mock_defs, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value="some memory") as mock_preflight:
        mock_chat.return_value = final_msg
        result = await run_agent("Scan code", max_iterations=1, allowed_scopes=["repo:read"])

    mock_defs.assert_called_once_with([
        "scan_directory",
        "find_in_code",
        "read_file",
        "grep",
    ])
    mock_preflight.assert_not_called()
    assert result.memory_context_used is False


@pytest.mark.asyncio
async def test_run_agent_memory_context_used_when_preflight_returns_content():
    """memory_context_used=True and memory_hits>0 when preflight finds results."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}
    preflight_result = "Prior memory\n[0.87] some/path\nsome chunk\n\n---\n\n[0.72] other/path\nother chunk"

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=preflight_result):
        mock_chat.return_value = final_msg
        result = await run_agent("Find route handlers", max_iterations=1)

    assert result.memory_context_used is True
    assert result.memory_hits == 2


@pytest.mark.asyncio
async def test_run_agent_memory_preflight_is_best_effort():
    """A stalled embedding lookup must not consume the agent run budget."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    async def stalled_preflight(*args, **kwargs):
        await asyncio.sleep(1)
        return "late memory"

    with patch("app.agent_runner.config.OLLAMA_AGENT_MEMORY_TIMEOUT", 0.01), \
             patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
             patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
             patch("app.agent_runner._preflight_memory", side_effect=stalled_preflight), \
             patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
                   return_value={"passed": True}):
        mock_chat.return_value = final_msg
        result = await run_agent("Find route handlers", max_iterations=1)

    assert result.stopped_reason == "final_answer"
    assert result.memory_context_used is False


@pytest.mark.asyncio
async def test_run_agent_stops_on_model_error():
    """When chat_with_tools returns an error dict, loop stops with model_error."""
    error_msg = {"error": "Ollama timeout"}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]):
        mock_chat.return_value = error_msg

        result = await run_agent("Any task", max_iterations=5)

    assert result.stopped_reason == "model_error"
    assert "Ollama timeout" in result.final_answer
    assert result.iterations == 1
    assert mock_chat.await_args.kwargs["timeout"] == pytest.approx(config.OLLAMA_AGENT_CALL_TIMEOUT)


@pytest.mark.asyncio
async def test_run_agent_stops_at_max_iterations():
    """When synthesis fails, max-iteration runs still surface gathered evidence."""
    tool_call_msg = {
        "role": "assistant",
        "content": "Still thinking...",
        "tool_calls": [{"function": {"name": "health_check", "arguments": {}}}],
    }

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"error": "empty final answer"}):
        mock_chat.return_value = tool_call_msg
        mock_exec.return_value = ToolResult(ok=True, data="health: ok")

        result = await run_agent("Any task", max_iterations=3)

    assert result.stopped_reason == "max_iterations"
    assert result.iterations == 3
    assert result.final_answer.startswith("Partial answer from tool evidence:")
    assert "health_check {}" in result.final_answer
    assert "health: ok" in result.final_answer


@pytest.mark.asyncio
async def test_run_agent_synthesizes_answer_at_max_iterations_when_evidence_exists():
    """Useful evidence should still produce a final answer at the iteration ceiling."""
    tool_call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"file": "owner/repo/app.py"}}}],
    }

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="# context-engine")), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "The first heading is # context-engine."}) as mock_answer, \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.return_value = tool_call_msg

        result = await run_agent("Read heading", max_iterations=1)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "The first heading is # context-engine."
    mock_answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_agent_synthesizes_before_final_iteration_tool_selection():
    """The final iteration should be reserved for synthesis once evidence exists."""
    tool_call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"file": "owner/repo/app.py"}}}],
    }

    with patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock) as mock_select, \
         patch("app.agent_runner.tool_registry.get_tool_definitions",
               return_value=[{"type": "function", "function": {"name": "read_file"}}]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="# context-engine")), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "The first heading is # context-engine."}) as mock_answer, \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""):
        mock_select.return_value = tool_call_msg["tool_calls"][0]

        result = await run_agent("Read heading", max_iterations=2)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "The first heading is # context-engine."
    assert len(result.tool_calls_made) == 1
    mock_answer.assert_awaited_once()
    mock_select.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_agent_timeout():
    """When elapsed time exceeds budget, loop stops with timeout."""
    tool_call_msg = {
        "role": "assistant",
        "content": "thinking",
        "tool_calls": [{"function": {"name": "health_check", "arguments": {}}}],
    }

    with patch("app.agent_runner.config.OLLAMA_AGENT_TIMEOUT", -1.0), \
        patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
        patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
        patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
        patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""):
        mock_chat.return_value = tool_call_msg
        mock_exec.return_value = ToolResult(ok=True, data="health: ok")

        result = await run_agent("Any task", max_iterations=10)

    assert result.stopped_reason == "timeout"


@pytest.mark.asyncio
async def test_run_agent_coerces_string_arguments():
    """Tool call arguments encoded as JSON strings are coerced to dict."""
    import json
    args = json.dumps({"path": "owner/repo/app"})

    tool_call_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "scan_directory", "arguments": args}}],
    }
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec:
        mock_chat.side_effect = [tool_call_msg, final_msg]
        mock_exec.return_value = ToolResult(ok=True, data='{"files": [], "count": 0}')

        result = await run_agent("Scan", max_iterations=5)

    called_args = mock_exec.call_args[0][1]
    assert isinstance(called_args, dict)
    assert called_args == {"path": "owner/repo/app"}


@pytest.mark.asyncio
async def test_run_agent_custom_system_prompt():
    """Custom system_prompt is placed in first message."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    captured_messages = []

    async def capture_chat(messages, tools, model=None, timeout=None):
        captured_messages.extend(messages)
        return final_msg

    with patch("app.agent_runner.inference.chat_with_tools", side_effect=capture_chat), \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]):
        await run_agent("Task", system_prompt="Custom prompt for testing.", max_iterations=1)

    assert captured_messages[0]["role"] == "system"
    assert captured_messages[0]["content"].startswith("Custom prompt for testing.")
    assert "Enabled tools: (none)." in captured_messages[0]["content"]


@pytest.mark.asyncio
async def test_run_agent_message_history_in_result():
    """Result includes full message_history for debugging."""
    final_msg = {"role": "assistant", "content": "Result.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]):
        mock_chat.return_value = final_msg

        result = await run_agent("Task", max_iterations=1)

    assert len(result.message_history) == 3
    assert result.message_history[0]["role"] == "system"
    assert result.message_history[1]["role"] == "user"
    assert result.message_history[2]["role"] == "assistant"


@pytest.mark.asyncio
async def test_run_agent_plan_state_captured_from_update_plan():
    """When the model calls update_plan, plan_state is captured on AgentResult."""
    import json

    update_plan_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {
            "name": "update_plan",
            "arguments": {
                "goal": "Find all route handlers",
                "steps": ["search_memory", "scan_directory", "read_file"],
            },
        }}],
    }
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    plan_data = json.dumps({
        "goal": "Find all route handlers",
        "steps": ["search_memory", "scan_directory", "read_file"],
        "current_step": 0,
        "blockers": [],
    })

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.side_effect = [update_plan_msg, final_msg]
        mock_exec.return_value = ToolResult(ok=True, data=plan_data)

        result = await run_agent("Find all route handlers", max_iterations=5)

    assert result.plan_state.get("goal") == "Find all route handlers"
    assert result.plan_state.get("steps") == ["search_memory", "scan_directory", "read_file"]


@pytest.mark.asyncio
async def test_run_agent_plan_state_empty_when_update_plan_not_called():
    """plan_state is empty dict when the model never calls update_plan."""
    final_msg = {"role": "assistant", "content": "Done.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""):
        mock_chat.return_value = final_msg
        result = await run_agent("Quick task", max_iterations=1)

    assert result.plan_state == {}


@pytest.mark.asyncio
async def test_run_agent_scope_denied_serialized_to_model():
    """When a tool is scope-denied, the error string is fed back to the model."""
    tool_call_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"file": "owner/repo/f.py"}}}],
    }
    final_msg = {"role": "assistant", "content": "Cannot read files.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": True}):
        mock_chat.side_effect = [tool_call_msg, final_msg]
        mock_exec.return_value = ToolResult(
            ok=False,
            data="tool 'read_file' requires scope ['repo:read']",
            error_type="scope_denied",
            retryable=False,
            recovery_hint="Add one of ['repo:read'] to allowed_scopes",
        )

        result = await run_agent("Read a file", max_iterations=5,
                                  allowed_scopes=["memory:read"])

    assert result.stopped_reason == "final_answer"
    # The tool message in history should contain the scope_denied error
    tool_messages = [m for m in result.message_history if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "scope_denied" in tool_messages[0]["content"]


# ── _verify_answer ─────────────────────────────────────────────────────────────

_GOOD_VERIFICATION = (
    '{"passed": true, "rationale": "Answer matches evidence.", '
    '"unsupported_claims": [], "evidence_gap": false}'
)
_FAIL_VERIFICATION = (
    '{"passed": false, "rationale": "No tool evidence for claim X.", '
    '"unsupported_claims": ["claim X"], "evidence_gap": true}'
)


@pytest.mark.asyncio
async def test_verify_answer_passed():
    """Happy path — model returns passed=true."""
    with patch(
        "app.agent_runner.inference.verify_agent_answer",
        new_callable=AsyncMock,
        return_value={
            "passed": True,
            "rationale": "Answer matches evidence.",
            "unsupported_claims": [],
            "evidence_gap": False,
        },
    ):
        result = await _verify_answer(
            task="Find routes",
            final_answer="There are 3 routes.",
            messages=[{"role": "tool", "content": "found 3 .py files"}],
            tool_defs=[],
            plan_state={"goal": "Find routes"},
        )

    assert result["passed"] is True
    assert isinstance(result["rationale"], str)
    assert isinstance(result["unsupported_claims"], list)
    assert result["evidence_gap"] is False


@pytest.mark.asyncio
async def test_verify_answer_failed_with_unsupported_claims():
    """Verifier returns passed=false with unsupported claims."""
    with patch(
        "app.agent_runner.inference.verify_agent_answer",
        new_callable=AsyncMock,
        return_value={
            "passed": False,
            "rationale": "No evidence for claim X.",
            "unsupported_claims": ["claim X"],
            "evidence_gap": True,
        },
    ):
        result = await _verify_answer(
            task="Find routes",
            final_answer="There are 3 routes and a websocket handler.",
            messages=[],
            tool_defs=[],
            plan_state={},
        )

    assert result["passed"] is False
    assert "claim X" in result["unsupported_claims"]
    assert result["evidence_gap"] is True


@pytest.mark.asyncio
async def test_verify_answer_parse_failure_degrades_gracefully():
    """When the model returns non-JSON, result has passed=None and error=parse_failed."""
    with patch(
        "app.agent_runner.inference.verify_agent_answer",
        new_callable=AsyncMock,
        return_value={"error": "parse_failed"},
    ):
        result = await _verify_answer("task", "answer", [], [], {})

    assert result["passed"] is None
    assert result["error"] == "parse_failed"


@pytest.mark.asyncio
async def test_verify_answer_exception_returns_unavailable():
    """When the schema verifier raises, result degrades to verifier_unavailable."""
    with patch("app.agent_runner.inference.verify_agent_answer",
               new_callable=AsyncMock, side_effect=RuntimeError("connection refused")):
        result = await _verify_answer("task", "answer", [], [], {})

    assert result["passed"] is None
    assert result["error"] == "verifier_unavailable"


@pytest.mark.asyncio
async def test_verify_answer_timeout_degrades_gracefully():
    """A stalled verifier must not hold a completed agent result."""
    with patch("app.agent_runner.inference.generation_provider.chat", new_callable=AsyncMock,
               side_effect=httpx.ReadTimeout("slow")) as mock_chat:
        result = await _verify_answer("task", "answer", [], [], {})

    assert result == {"passed": None, "error": "verifier_timeout"}
    assert mock_chat.await_args.args[0].timeout == config.OLLAMA_AGENT_VERIFY_TIMEOUT


@pytest.mark.asyncio
async def test_verify_answer_uses_plan_goal_when_present():
    """Verifier uses plan_state.goal rather than task when available."""
    captured_prompts = []

    async def capture_gen(prompt: str, timeout=None) -> dict:
        captured_prompts.append(prompt)
        return {
            "passed": True,
            "rationale": "ok",
            "unsupported_claims": [],
            "evidence_gap": False,
        }

    with patch("app.agent_runner.inference.verify_agent_answer", side_effect=capture_gen):
        await _verify_answer(
            task="generic task",
            final_answer="answer",
            messages=[],
            tool_defs=[],
            plan_state={"goal": "specific goal from update_plan"},
        )

    assert "specific goal from update_plan" in captured_prompts[0]
    assert "generic task" not in captured_prompts[0]


@pytest.mark.asyncio
async def test_run_agent_verification_populated_on_final_answer():
    """When run_agent stops with final_answer, verification dict is populated."""
    final_msg = {"role": "assistant", "content": "Routes are in main.py.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner.inference.verify_agent_answer", new_callable=AsyncMock) as mock_gen:
        mock_chat.return_value = final_msg
        mock_gen.return_value = {
            "passed": True,
            "rationale": "Good.",
            "unsupported_claims": [],
            "evidence_gap": False,
        }

        result = await run_agent("Find routes", max_iterations=1)

    assert result.stopped_reason == "final_answer"
    assert result.verification.get("passed") is True
    assert isinstance(result.verification.get("rationale"), str)


@pytest.mark.asyncio
async def test_run_agent_verification_empty_on_max_iterations():
    """When run_agent stops at max_iterations, verification is not run — stays empty."""
    tool_call_msg = {
        "role": "assistant",
        "content": "Thinking...",
        "tool_calls": [{"function": {"name": "health_check", "arguments": {}}}],
    }

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner.inference.generate_reasoning", new_callable=AsyncMock) as mock_gen:
        mock_chat.return_value = tool_call_msg
        mock_exec.return_value = ToolResult(ok=True, data="ok")

        result = await run_agent("Any task", max_iterations=2)

    assert result.stopped_reason == "max_iterations"
    assert result.verification == {}
    mock_gen.assert_not_called()


# ── repair iteration ───────────────────────────────────────────────────────────

def test_build_repair_prompt_includes_claims_and_rationale():
    v = {
        "passed": False,
        "rationale": "No evidence for the websocket claim.",
        "unsupported_claims": ["websocket handler exists", "routes return JSON"],
    }
    prompt = _build_repair_prompt(v)
    assert "No evidence for the websocket claim." in prompt
    assert "websocket handler exists" in prompt
    assert "routes return JSON" in prompt
    assert "Use tools" in prompt


def test_build_repair_prompt_handles_empty_claims():
    v = {"passed": False, "rationale": "Answer is vague.", "unsupported_claims": []}
    prompt = _build_repair_prompt(v)
    assert "Answer is vague." in prompt
    assert "Candidates" not in prompt  # no claim list injected


@pytest.mark.asyncio
async def test_run_agent_repair_succeeds_updates_stopped_reason():
    """When first verification fails, repair pass fires and re-verification passes."""
    first_final = {"role": "assistant", "content": "Partial answer.", "tool_calls": []}
    repair_final = {"role": "assistant", "content": "Corrected answer.", "tool_calls": []}

    fail_verif = {"passed": False, "rationale": "Missing evidence.", "unsupported_claims": ["claim X"]}
    pass_verif = {"passed": True, "rationale": "Evidence found.", "unsupported_claims": [], "evidence_gap": False}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock) as mock_verify:
        mock_chat.side_effect = [first_final, repair_final]
        mock_verify.side_effect = [fail_verif, pass_verif]

        result = await run_agent("Find routes", max_iterations=5)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "Corrected answer."
    assert result.verification.get("passed") is True
    assert result.verification.get("repaired") is True
    assert mock_verify.call_count == 2


@pytest.mark.asyncio
async def test_run_agent_verification_failed_when_repair_also_fails():
    """When repair pass also fails verification, stopped_reason is verification_failed."""
    first_final = {"role": "assistant", "content": "Bad answer.", "tool_calls": []}
    repair_final = {"role": "assistant", "content": "Still bad.", "tool_calls": []}

    fail_verif = {"passed": False, "rationale": "Still no evidence.", "unsupported_claims": ["claim X"]}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value=fail_verif):
        mock_chat.side_effect = [first_final, repair_final]

        result = await run_agent("Find routes", max_iterations=5)

    assert result.stopped_reason == "verification_failed"
    assert result.final_answer.startswith("[NOT VERIFIED: the checker rejected this answer.")
    assert "Still no evidence." in result.final_answer
    assert result.final_answer.endswith("Still bad.")     # the repaired answer, not the first one
    assert result.verification.get("passed") is False
    assert result.verification.get("repaired") is True


@pytest.mark.asyncio
async def test_run_agent_does_not_reverify_when_repair_pass_errors():
    """A repair pass that ends in a model error has no new answer to verify."""
    first_final = {"role": "assistant", "content": "Bad answer.", "tool_calls": []}
    fail_verif = {"passed": False, "rationale": "No evidence.", "unsupported_claims": ["claim X"]}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value=fail_verif) as mock_verify:
        mock_chat.side_effect = [first_final, {"error": "timeout after 300s — model took too long"}]

        result = await run_agent("Find routes", max_iterations=5)

    assert mock_verify.await_count == 1
    assert result.stopped_reason == "verification_failed"
    assert result.final_answer.endswith("Bad answer.")
    assert "repaired" not in result.verification


def test_synthesis_timeout_uses_call_limit_bounded_by_budget(monkeypatch):
    import time as _time
    from app.agent_runner import _synthesis_timeout
    monkeypatch.setattr(config, "OLLAMA_AGENT_CALL_TIMEOUT", 300.0)
    now = _time.monotonic()

    assert _synthesis_timeout(now, budget=900.0) == pytest.approx(300.0, abs=1)
    assert _synthesis_timeout(now - 850, budget=900.0) == pytest.approx(50.0, abs=1)
    assert _synthesis_timeout(now - 1000, budget=900.0) == 0.0


@pytest.mark.asyncio
async def test_run_agent_verifier_outage_labels_the_answer():
    final_msg = {"role": "assistant", "content": "Invented conclusion.", "tool_calls": []}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               return_value={"passed": None, "error": "parse_failed"}):
        mock_chat.return_value = final_msg

        result = await run_agent("Find routes", max_iterations=1)

    assert result.stopped_reason == "verification_unavailable"
    assert result.final_answer.startswith("[NOT VERIFIED: the checker could not run (parse_failed)")
    assert result.final_answer.endswith("Invented conclusion.")


@pytest.mark.asyncio
async def test_run_agent_no_repair_when_verification_passes():
    """When first verification passes, repair pass is never entered."""
    final_msg = {"role": "assistant", "content": "Good answer.", "tool_calls": []}
    pass_verif = {"passed": True, "rationale": "All good.", "unsupported_claims": [], "evidence_gap": False}

    with patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value=pass_verif) as mock_verify:
        mock_chat.return_value = final_msg

        result = await run_agent("Find routes", max_iterations=5)

    assert result.stopped_reason == "final_answer"
    assert result.verification.get("repaired") is not True
    mock_verify.assert_called_once()  # only the initial verification, no repair


@pytest.mark.asyncio
async def test_run_agent_repair_prompt_injected_as_user_message():
    """The repair prompt is injected as a user-role message before the repair loop."""
    first_final = {"role": "assistant", "content": "Incomplete.", "tool_calls": []}
    repair_final = {"role": "assistant", "content": "Fixed.", "tool_calls": []}

    fail_verif = {"passed": False, "rationale": "Missing data.", "unsupported_claims": ["missing claim"]}
    pass_verif = {"passed": True, "rationale": "Good now.", "unsupported_claims": [], "evidence_gap": False}

    captured_messages: list[list] = []

    async def capture_chat(messages, tools, model=None, timeout=None):
        captured_messages.append(list(messages))
        if len(captured_messages) == 1:
            return first_final
        return repair_final

    with patch("app.agent_runner.inference.chat_with_tools", side_effect=capture_chat), \
         patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock,
               side_effect=[fail_verif, pass_verif]):
        await run_agent("Find routes", max_iterations=5)

    # The second chat call should have a user message containing the repair instructions
    second_call_messages = captured_messages[1]
    user_msgs = [m for m in second_call_messages if m.get("role") == "user"]
    repair_user_msgs = [m for m in user_msgs if "flagged" in m.get("content", "")]
    assert len(repair_user_msgs) == 1
    assert "missing claim" in repair_user_msgs[0]["content"]


# ── verifier evidence ─────────────────────────────────────────────────────────

def test_verifier_reads_the_conversation_up_to_the_last_tool_result():
    messages = [
        {"role": "user", "content": "task"},
        {"role": "tool", "content": "evidence"},
        {"role": "assistant", "content": "the answer under review"},
    ]

    assert _through_last_tool_result(messages) == messages[:2]
    assert _through_last_tool_result(messages[:1]) == []


@pytest.mark.asyncio
async def test_run_agent_model_override_reaches_primary_selection():
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    selected = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/a.py"}}}

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, {"finish": True}]) as mock_select, \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "done"}), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="body")), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value={"passed": True}):
        await run_agent("Read a.py", tools=["read_file"], max_iterations=3, model="override-model")

    assert all(call.kwargs["model"] == "override-model" for call in mock_select.await_args_list)


def test_evidence_coverage_credits_the_file_really_read():
    from app.agent_runner import _evidence_coverage

    calls = [{"name": "read_file", "arguments": {"file": "o/r/wrong/a.py"},
              "corrected_path": "o/r/a.py", "result": "Note: ..."}]
    assert _evidence_coverage(["o/r/a.py"], calls)["complete"] is True
    assert _evidence_coverage(["o/r/wrong/a.py"], calls)["complete"] is False


@pytest.mark.asyncio
async def test_run_agent_does_not_repeat_a_failed_tool_call():
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    wrong = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/app/mcp.py"}}}
    right = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/mcp.py"}}}
    not_found = ToolResult(ok=False, data="file not found: 'owner/repo/app/mcp.py'",
                           error_type="needs_confirmation", retryable=True,
                           candidates=["owner/repo/mcp.py"])

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[wrong, wrong, right, {"finish": True}]), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "RUN_TIMEOUT defaults to 900."}), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               side_effect=[not_found, ToolResult(ok=True, data="RUN_TIMEOUT = 900")]) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value={"passed": True}):
        result = await run_agent("Find the run timeout", tools=["read_file"], max_iterations=5)

    assert mock_exec.await_count == 2
    assert result.stopped_reason == "final_answer"
    nudges = [m["content"] for m in result.message_history if m.get("role") == "user"]
    assert any("already ran and returned" in n and "owner/repo/mcp.py" in n for n in nudges)


@pytest.mark.asyncio
async def test_verify_answer_retries_with_less_evidence_after_overflow():
    prompts = []

    async def verifier(prompt, timeout=None):
        prompts.append(prompt)
        if len(prompts) == 1:
            return {"error": "400 — request (6000 tokens) exceeds the available context size (4096 tokens)"}
        return {"passed": True, "rationale": "ok", "unsupported_claims": [], "evidence_gap": False}

    messages = [{"role": "tool", "content": "z" * 2500} for _ in range(5)]
    with patch("app.agent_runner.inference.verify_agent_answer", side_effect=verifier):
        result = await _verify_answer("task", "answer", messages, [], {})

    assert result["passed"] is True
    assert len(prompts) == 2 and len(prompts[1]) < len(prompts[0])


@pytest.mark.asyncio
async def test_repair_pass_does_not_rerun_a_search_from_the_first_pass():
    tool_defs = [{"type": "function", "function": {"name": "find_in_code", "parameters": {"type": "object"}}}]
    search = {"function": {"name": "find_in_code", "arguments": {"query": "path traversal guard"}}}
    answers = iter(["First answer.", "Repaired answer."])

    async def answer(*args, **kwargs):
        return {"final_answer": next(answers)}

    verdicts = iter([
        {"passed": False, "rationale": "gap", "unsupported_claims": ["x"], "evidence_gap": True},
        {"passed": True, "rationale": "ok", "unsupported_claims": [], "evidence_gap": False},
    ])

    async def verify(*args, **kwargs):
        return next(verdicts)

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[search, {"finish": True}, search]), \
         patch("app.agent_runner.inference.answer_from_evidence", side_effect=answer), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="repo_reader.py:56 (in safe_resolve, line 53)")) as mock_exec, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", side_effect=verify):
        result = await run_agent("Find the guard", tools=["find_in_code"], max_iterations=4)

    assert mock_exec.await_count == 1
    assert result.final_answer == "Repaired answer."
    assert result.stopped_reason == "final_answer"


@pytest.mark.asyncio
async def test_verifier_prompt_treats_goal_premises_as_given():
    captured = []

    async def capture(prompt, timeout=None):
        captured.append(prompt)
        return {"passed": True, "rationale": "", "unsupported_claims": [], "evidence_gap": False}

    with patch("app.agent_runner.inference.verify_agent_answer", side_effect=capture):
        await _verify_answer("task", "answer", [], [], {})

    assert "Treat facts stated in the GOAL as given" in captured[0]
    assert "names a different setting, function, or file" in captured[0]


@pytest.mark.asyncio
async def test_model_error_after_evidence_still_answers_from_that_evidence():
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    selected = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/a.py"}}}

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, {"error": "500 Internal Server Error"}]), \
         patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock,
               return_value={"error": "500 Internal Server Error"}), \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "a.py defines X."}), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="X = 1")), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value={"passed": True}):
        result = await run_agent("What does a.py define?", tools=["read_file"], max_iterations=4)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "a.py defines X."


@pytest.mark.asyncio
async def test_model_error_without_evidence_still_stops():
    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=[]), \
         patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock,
               return_value={"error": "500 Internal Server Error"}), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""):
        result = await run_agent("Anything", max_iterations=2)

    assert result.stopped_reason == "model_error"


@pytest.mark.asyncio
async def test_second_repeat_of_a_failed_call_answers_from_evidence():
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
                 {"type": "function", "function": {"name": "scan_directory", "parameters": {"type": "object"}}}]
    good = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/mcp.py"}}}
    dead = {"function": {"name": "scan_directory", "arguments": {"path": "owner/repo/missing"}}}

    async def execute(name, arguments, allowed_scopes=None):
        if name == "read_file":
            return ToolResult(ok=True, data="RUN_TIMEOUT = 900")
        return ToolResult(ok=False, data="path not found", error_type="needs_confirmation")

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[good, dead, dead, dead, dead]) as mock_select, \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "RUN_TIMEOUT defaults to 900."}), \
         patch("app.agent_runner.tool_registry.execute_tool", side_effect=execute), \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock, return_value=""), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value={"passed": True}):
        result = await run_agent("Find the run timeout", tools=["read_file", "scan_directory"], max_iterations=10)

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "RUN_TIMEOUT defaults to 900."
    assert result.iterations == 4
    assert mock_select.await_count == 4


@pytest.mark.asyncio
async def test_selection_timeout_is_not_retried_with_a_longer_call():
    """A second, longer call after a timeout only adds load to a slow model."""
    tool_defs = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    selected = {"function": {"name": "read_file", "arguments": {"file": "owner/repo/a.py"}}}
    timed_out = {"error": "structured tool selection timed out after 45s", "timed_out": True}

    with patch("app.agent_runner.tool_registry.get_tool_definitions", return_value=tool_defs), \
         patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock,
               side_effect=[selected, timed_out]), \
         patch("app.agent_runner.inference.chat_with_tools", new_callable=AsyncMock) as mock_chat, \
         patch("app.agent_runner.inference.answer_from_evidence", new_callable=AsyncMock,
               return_value={"final_answer": "a.py defines X."}), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="X = 1")), \
         patch("app.agent_runner._verify_answer", new_callable=AsyncMock, return_value={"passed": True}):
        result = await run_agent("What does a.py define?", tools=["read_file"], max_iterations=5)

    mock_chat.assert_not_awaited()
    assert result.final_answer == "a.py defines X."


@pytest.mark.asyncio
async def test_select_answer_and_verify_prompts_share_the_evidence_prefix():
    """The three steps must differ only after the evidence, or Ollama re-reads it."""
    requests = []

    async def model(request):
        requests.append(request)
        prompt = request.messages[1]["content"]
        if "FINAL ANSWER" in prompt:
            return {"content": '{"passed":true,"rationale":"","unsupported_claims":[],"evidence_gap":false}'}
        if request.response_schema is None:
            return {"content": "a.py sets X to 1."}
        if '"role":"tool"' in prompt:
            return {"content": '{"action":"finish"}'}
        return {"content": '{"action":"call_tool","name":"read_file","arguments":{"file":"owner/repo/a.py"}}'}

    with patch("app.agent_runner.inference.generation_provider.chat", side_effect=model), \
         patch("app.agent_runner.tool_registry.execute_tool", new_callable=AsyncMock,
               return_value=ToolResult(ok=True, data="X = 1 " * 200)):
        result = await run_agent("What is X?", tools=["read_file", "grep"], max_iterations=5)

    assert result.verification["passed"] is True
    _, finish, answer, verify = requests
    assert finish.messages[0] == answer.messages[0] == verify.messages[0]
    prompts = [r.messages[1]["content"] for r in (finish, answer, verify)]
    shared = os.path.commonprefix(prompts)
    assert shared.count("X = 1 ") == 200
