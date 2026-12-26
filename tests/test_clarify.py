"""Tests for clarify.py, and for stopping an agent that goes in circles."""

import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

import mcp_server
from app import config, keyword_index
from app.agent_runner import run_agent
from app.clarify import ask_back
from app.tool_registry import ToolResult

APP = "owner/my-app"


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    (tmp_path / APP / "src").mkdir(parents=True)
    (tmp_path / APP / "src" / "mailer.py").write_text("def send():\n    pass\n")
    return tmp_path


def test_a_question_without_a_place_is_asked_back_with_suggestions():
    keyword_index.sync(APP, {f"{APP}/src/mailer.py": ["send the reminder emails"]})
    text = ask_back("How do reminder emails get sent?")
    assert text.startswith("[NEEDS DETAIL") and "owner/repo" in text and f"- {APP}/src/mailer.py" in text


@pytest.mark.parametrize("task", [
    f"In {APP}, how do reminder emails get sent?",
    "In my-app, how do reminder emails get sent?",
    "How does mailer.py send reminders?",
    "What does send_reminder do?",
    "What does `send` do?",
])
def test_any_place_or_code_name_lets_the_question_through(task):
    assert ask_back(task) == ""


def test_required_paths_are_a_place():
    assert ask_back("How do reminders get sent?", [f"{APP}/src/mailer.py"]) == ""


@pytest.mark.asyncio
async def test_a_vague_question_never_reaches_the_model():
    with patch("app.agent_runner._execute_loop", AsyncMock()) as loop:
        result = await run_agent("Why is it so slow?")
    loop.assert_not_awaited()
    assert result.stopped_reason == "needs_detail" and result.iterations == 0
    shown = mcp_server._summarize_payload("investigate_codebase", {
        "stopped_reason": result.stopped_reason, "status": "blocked", "final_answer": result.final_answer})
    assert shown == result.final_answer


@pytest.mark.asyncio
async def test_an_agent_going_in_circles_has_to_answer(monkeypatch):
    monkeypatch.setattr(config, "AGENT_FIRST_READS_CHARS", 0)
    steps = iter(range(100))
    select = AsyncMock(side_effect=lambda *a, **k: {
        "function": {"name": "scan_directory", "arguments": {"path": f"{APP}/{next(steps)}"}}})
    with (
        patch("app.agent_runner.inference.select_tool_call", select),
        patch("app.agent_runner.inference.answer_from_evidence", AsyncMock(return_value={"final_answer": "Found it."})),
        patch("app.agent_runner.tool_registry.execute_tool", AsyncMock(return_value=ToolResult(ok=True, data="same listing"))),
        patch("app.agent_runner._preflight_memory", AsyncMock(return_value="")),
        patch("app.agent_runner._verify_answer", AsyncMock(return_value={"passed": True})),
    ):
        result = await run_agent(f"In {APP}, how do reminders work?", max_iterations=10)
    assert result.final_answer == "Found it." and result.stopped_reason == "final_answer"
    assert select.await_count == 4   # the first result is new, the next three are not
