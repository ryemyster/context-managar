"""Tests for direct_answers.py — questions answered by script, without the model."""

import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.agent_runner import run_agent
from app.direct_answers import answer_directly

DOC = "owner/repo/docs/ARCHITECTURE.md"
SRC = "owner/repo/src"
STALE = f"Which files, functions or environment variables named in {DOC} do not exist in {SRC} any more?"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    files = {
        DOC: (
            "# Page\n"
            "`types.ts` and `gone.ts`; see [access](HTTP_ACCESS.md).\n"
            "`loadConfig()` replaced `oldLoader()` and `OldFormat`.\n"
            "Set `APP_TOKEN` or `APP_OLD_FLAG`. A `partial` result is kept.\n"
            "```\nsrc/server.js\ntests/server.test.ts\n```\n"
        ),
        f"{SRC}/types.ts": "export type Row = {}\n",
        f"{SRC}/server.ts": "export function loadConfig() { return process.env.APP_TOKEN }\nloadConfig()\n",
        f"{SRC}/extra.ts": "const port = process.env['APP_PORT']\n",
        "owner/repo/tests/server.test.ts": "import '../src/server'\n",
        "owner/repo/CHANGELOG.md": "Removed OldFormat.\n",
        f"{SRC}/.env": "SECRET_VALUE=hunter2\n",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return tmp_path


def section(text, title):
    return next(part for part in text.split("\n\n") if part.startswith(title))


def test_stale_names_are_split_from_names_that_live_elsewhere(repo):
    result = answer_directly(STALE, [DOC, f"{SRC}/types.ts"])

    nowhere = section(result.text, "Named in the document but found nowhere")
    assert "gone.ts (line 2)" in nowhere
    assert "oldLoader (line 3)" in nowhere
    assert "APP_OLD_FLAG (line 4)" in nowhere
    assert "(3)" in nowhere
    elsewhere = section(result.text, "Not in the folder, but found elsewhere")
    assert "OldFormat (line 3): owner/repo/CHANGELOG.md" in elsewhere
    assert "tests/server.test.ts (line 7): owner/repo/tests/server.test.ts" in elsewhere
    assert "HTTP_ACCESS" not in result.text   # part of a link, not a setting


def test_the_other_direction_is_reported_too(repo):
    result = answer_directly(f"Which files in {SRC} are missing from {DOC}?")

    unnamed = section(result.text, "Files in the folder that the document does not name")
    assert f"{SRC}/extra.ts" in unnamed
    assert "server.ts" not in unnamed   # the document names it as server.js
    assert "- APP_PORT" in section(result.text, "Environment variables")


def test_what_was_not_checked_is_stated(repo):
    text = answer_directly(STALE).text
    assert "Plain words in backticks were not checked: partial." in text


def test_secret_files_are_neither_read_nor_listed(repo):
    for task in (STALE, f"Where is SECRET_VALUE used in {SRC}?"):
        text = answer_directly(task).text
        assert "hunter2" not in text
        assert ".env" not in text.replace("process.env", "")


def test_find_name_matches_whole_names_and_marks_the_definition(repo):
    (repo / SRC / "other.ts").write_text("loadConfigFile()\n")
    text = answer_directly(f"Which files call `loadConfig` in {SRC}?").text

    assert "lines with `loadConfig`: 2, in files: 1" in text
    assert f"{SRC}/server.ts:1:" in text and "(definition)" in text
    assert "loadConfigFile" not in text


def test_find_name_lists_every_hit_and_says_what_it_searched(repo):
    (repo / SRC / "many.py").write_text("use_it()\n" * 150)
    (repo / SRC / "page.vue").write_text("use_it\n")
    assert "lines with `use_it`: 150" in answer_directly(f"Where is use_it called in {SRC}?").text

    text = answer_directly(f"Where is never_there used in {SRC}?").text
    assert "lines with `never_there`: 0" in text
    assert ".vue, were not searched" in text


def test_definitions_come_first_and_documents_last(repo):
    (repo / SRC / "a_user.py").write_text("print(RUN_LIMIT)\nif RUN_LIMIT == 3: pass\n")
    (repo / SRC / "settings.py").write_text("RUN_LIMIT: int = 3\n")
    (repo / SRC / "a_notes.md").write_text("RUN_LIMIT = 3 by default\n")
    text = answer_directly(f"Find where RUN_LIMIT is defined in {SRC}.").text

    hits = [line for line in text.splitlines() if line.startswith("- ")]
    assert hits[0].startswith(f"- {SRC}/settings.py:1:") and hits[0].endswith("(definition)")
    assert "a_notes.md" in hits[-1]
    assert text.count("(definition)") == 1


@pytest.mark.parametrize("question", [
    "Which files call `loadConfig` in {src}?",
    "Where is loadConfig used in {src}?",
    "Where is the function loadConfig() called in {src}?",
    "In {src}, list every reference to loadConfig.",
    "Find all usages of loadConfig in {src}",
    "What files import loadConfig in {src}?",
])
def test_common_ways_of_asking_where_a_name_is_used(repo, question):
    assert answer_directly(question.format(src=SRC)).tool == "find_name"


@pytest.mark.parametrize("task", [
    f"How does {SRC}/server.ts handle files named in {DOC} that do not exist?",
    f"Why is loadConfig used in {SRC}?",
    f"Which function in {SRC}/server.ts calls loadConfig?",
    f"Which files use loadConfig in {SRC}? What does it return?",
    f"In {SRC}: (1) list every use of loadConfig (2) summarise it",
    f"List all the FastAPI route handler functions in {SRC}/server.ts. What paths are defined?",
    f"List every function in {SRC} that is called before loadConfig finishes",
    f"Where are loadConfig and oldLoader used in {SRC}?",
    f"Which files named in {DOC} do not exist in owner/repo/nope?",
    "Which files named in the README do not exist any more?",
    f"Where is loadConfig used in {SRC}/../../../../etc?",
])
def test_everything_else_goes_to_the_agent(repo, task):
    assert answer_directly(task) is None


def test_an_escaping_or_secret_path_is_never_used(repo):
    for path in (f"{SRC}/.env", "../../../etc/hosts", "owner/repo/../../../etc"):
        assert answer_directly(f"Where is SECRET_VALUE used in {path}?") is None


def test_a_required_file_that_was_not_read_goes_to_the_agent(repo):
    assert answer_directly(STALE, ["owner/repo/CHANGELOG.md"]) is None


@pytest.mark.asyncio
async def test_run_agent_returns_the_scripted_answer_without_a_model_call(repo):
    with patch("app.agent_runner.inference.select_tool_call", new_callable=AsyncMock) as select, \
         patch("app.agent_runner._preflight_memory", new_callable=AsyncMock) as memory:
        result = await run_agent(STALE, required_paths=[DOC])

    select.assert_not_awaited()
    memory.assert_not_awaited()
    assert result.stopped_reason == "final_answer"
    assert result.verification["passed"] is True
    assert result.verification["method"] == "script"
    assert result.tool_calls_made[0]["name"] == "compare_names"
    assert result.evidence_coverage["complete"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [
    {"tools": ["grep"]},
    {"system_prompt": "You are an auditor."},
    {"allowed_scopes": ["memory:read"]},
])
async def test_callers_can_still_choose_the_agent(repo, options):
    with patch("app.agent_runner.answer_directly") as direct, \
         patch("app.agent_runner._preflight_memory", new=AsyncMock(return_value="")), \
         patch("app.agent_runner._execute_loop",
               new=AsyncMock(return_value=("", "model_error", 1, [], {}))):
        await run_agent(STALE, **options)
    direct.assert_not_called()
