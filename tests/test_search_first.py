"""Tests for search_first.py — the search that runs before the agent's first step."""

import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.agent_runner import run_agent
from app.search_first import find_leads

APP = "owner/repo/app"
TASK = f"In {APP}, how does select_step handle a timeout, and is the call retried?"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "AGENT_SEARCH_FIRST_CHARS", 1500)
    app = tmp_path / APP
    app.mkdir(parents=True)
    (app / "loop.py").write_text("x = 1\nresult = select_step()\n")
    (app / "steps.py").write_text("def select_step():\n    # a timeout is not retried\n    return None\n")
    (app / ".env").write_text("select_step timeout retried SECRET\n")
    return tmp_path


def test_names_come_first_with_their_definition_then_matching_lines(repo):
    lines = find_leads(TASK).splitlines()

    assert "leads, not evidence" in lines[0]
    assert lines[1] == f"- {APP}/steps.py:1: def select_step(): (definition)"
    assert lines[2].startswith(f"- {APP}/loop.py:2:")
    assert any(line.startswith(f"- {APP}/steps.py:2: # a timeout is not retried") for line in lines)
    assert "SECRET" not in "\n".join(lines)


def test_plain_words_find_the_function_about_them(repo):
    (repo / APP / "other.py").write_text("def unrelated():\n    return 1\n\ndef timeout_only():\n    timeout = 1\n")
    leads = find_leads(f"In {APP}, what happens when a step has a timeout? Is it retried?")
    assert leads.splitlines()[1].startswith(f"- {APP}/steps.py:1: def select_step")
    assert "unrelated" not in leads


def test_a_named_file_narrows_the_search(repo):
    leads = find_leads(f"In {APP}, read loop.py: where does select_step get its timeout?")
    assert "loop.py:2:" in leads and "steps.py" not in leads


def test_a_path_can_be_relative_to_a_repository_named_in_the_question(repo):
    leads = find_leads("Repository owner/repo. In app/steps.py, how does select_step handle a timeout?")
    assert f"{APP}/steps.py:1:" in leads and "loop.py" not in leads


def test_results_stay_within_the_limit(repo, monkeypatch):
    (repo / APP / "many.py").write_text("select_step(timeout, retried)\n" * 200)
    monkeypatch.setattr(config, "AGENT_SEARCH_FIRST_CHARS", 400)
    assert 0 < len(find_leads(TASK)) <= 400


@pytest.mark.parametrize("task", [
    "How does select_step handle a timeout?",
    "How does owner/repo/nowhere handle a timeout?",
    f"What is in {APP}?",
])
def test_no_leads_without_a_place_or_anything_to_search_for(repo, task):
    assert find_leads(task) == ""


def test_zero_turns_it_off(repo, monkeypatch):
    monkeypatch.setattr(config, "AGENT_SEARCH_FIRST_CHARS", 0)
    assert find_leads(TASK) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("tools, expected", [(None, True), (["read_file"], False)])
async def test_the_agent_gets_the_leads_with_the_question(repo, tools, expected):
    loop = AsyncMock(return_value=("", "model_error", 1, [], {}))
    with patch("app.agent_runner._preflight_memory", new=AsyncMock(return_value="")), \
         patch("app.agent_runner._execute_loop", new=loop):
        await run_agent(TASK, tools=tools)
    question = loop.await_args.args[0][1]["content"]
    assert question.startswith(TASK)
    assert ("leads, not evidence" in question) is expected


@pytest.mark.asyncio
async def test_a_failed_search_does_not_stop_the_run(repo):
    loop = AsyncMock(return_value=("", "model_error", 1, [], {}))
    with patch("app.agent_runner._preflight_memory", new=AsyncMock(return_value="")), \
         patch("app.agent_runner.find_leads", side_effect=OSError("gone")), \
         patch("app.agent_runner._execute_loop", new=loop):
        await run_agent(TASK)
    loop.assert_awaited_once()
