"""Tests for first_reads.py — the source text the agent starts with."""

import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.agent_runner import run_agent
from app.first_reads import choose_reads
from app.inference import PINNED, agent_prefix

APP = "owner/repo/app"
FILLER = "".join(f"\ndef filler_{n}():\n    return {n}\n" for n in range(400))
RULES = (
    "def allowed(policy, role):\n    if policy.operation != role.operation:\n        return False\n    return True\n"
    + FILLER +
    "\ndef set_autonomy(\n    policy,\n    role,\n):\n    if not allowed(policy, role):\n        raise ValueError('refused')\n"
    "    return policy\n\n# set_autonomy is called by the console\n"
)
GUIDE = "# Guide\n\nIntro.\n\n## Talk to it\n\nSet `ROLE_URL` first.\n\n### Example\n\nrun it\n\n## Other\n\n" + "Unrelated text.\n\n" * 600


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "AGENT_FIRST_READS_CHARS", 7000)
    app = tmp_path / APP
    app.mkdir(parents=True)
    (app / "rules.py").write_text(RULES)
    (app / "guide.md").write_text(GUIDE)
    (app / "small.py").write_text("LIMIT = 3\n")
    (app / ".env").write_text("SECRET=1\n")
    return tmp_path


def shown(reads):
    return "\n".join(read.text for read in reads)


def test_a_named_function_is_shown_whole_with_the_function_it_calls(repo):
    text = shown(choose_reads(f"In {APP}/rules.py, which check inside set_autonomy refuses a policy?"))
    assert "raise ValueError('refused')" in text and "return policy" in text
    assert "if policy.operation != role.operation:" in text


def test_line_numbers_match_the_file(repo):
    lines = RULES.splitlines()
    for read in choose_reads(f"In {APP}/rules.py, how does set_autonomy work?"):
        for row in read.text.splitlines():
            number, _, content = row.partition("\t")
            assert lines[int(number) - 1] == content
        assert int(read.text.split("\t")[0]) == read.start


def test_a_quoted_section_is_shown_up_to_the_next_one(repo):
    text = shown(choose_reads(f'In {APP}/guide.md, section "Talk to it", which variable is set?'))
    assert "ROLE_URL" in text and "run it" in text and "Unrelated" not in text


def test_a_quoted_sentence_brings_its_paragraph(repo):
    (repo / APP / "guide.md").write_text(GUIDE + "\nThe role reads files\nand never writes them.\n\n" + "More.\n\n" * 600)
    text = shown(choose_reads(f'Is "The role reads files and never writes" in {APP}/guide.md still true?'))
    assert "and never writes them." in text


def test_every_named_file_gets_a_share_and_the_total_stays_within_the_limit(repo):
    reads = choose_reads(f"Do {APP}/rules.py and {APP}/guide.md and {APP}/small.py agree about set_autonomy and the section text?")
    assert {read.file.rsplit("/", 1)[1] for read in reads} == {"rules.py", "guide.md", "small.py"}
    assert len(shown(reads)) <= 7000
    assert all(len(read.text) <= config.AGENT_TOOL_RESULT_MAX_CHARS for read in reads)


def test_a_folder_is_narrowed_to_the_file_that_defines_the_function(repo):
    reads = choose_reads(f"In {APP}, what does set_autonomy raise?")
    assert {read.file for read in reads} == {f"{APP}/rules.py"}


def test_a_class_method_is_found(repo):
    (repo / APP / "service.ts").write_text(
        "export class Service {\n" + "  // note\n" * 900
        + "  private async load(\n    task: Task,\n    operation: string,\n  ): Promise<void> {\n    check(operation);\n  }\n}\n")
    assert "check(operation);" in shown(choose_reads(f"In {APP}/service.ts, how does `load` use its argument?"))


@pytest.mark.parametrize("task", [
    "What does set_autonomy do?", f"Give an overview of {APP}.", f"What is in {APP}/.env?", f"What is in {APP}/missing.py?",
])
def test_nothing_is_read_without_particular_code_to_read(repo, task):
    assert choose_reads(task) == []


def test_zero_turns_it_off(repo, monkeypatch):
    monkeypatch.setattr(config, "AGENT_FIRST_READS_CHARS", 0)
    assert choose_reads(f"In {APP}/small.py, what is LIMIT?") == []


def test_first_reads_stay_in_view_when_older_messages_are_dropped():
    pinned = {"role": "tool", "content": "THE PROOF " * 50, PINNED: True}
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, pinned,
                *({"role": "tool", "content": f"page {n} " * 200} for n in range(12))]
    prefix = agent_prefix(messages, [], 6000)
    assert "THE PROOF" in prefix and "page 11" in prefix and "page 0 " not in prefix
    assert PINNED not in prefix


@pytest.mark.asyncio
async def test_the_agent_can_answer_from_the_first_reads_alone(repo):
    with (
        patch("app.agent_runner.inference.select_tool_call", AsyncMock(return_value={"finish": True})) as select,
        patch("app.agent_runner.inference.answer_from_evidence", AsyncMock(return_value={"final_answer": "It is 3."})),
        patch("app.agent_runner.inference.verify_agent_answer",
              AsyncMock(return_value={"passed": True, "rationale": "", "unsupported_claims": []})) as verify,
        patch("app.agent_runner._preflight_memory", AsyncMock(return_value="")),
    ):
        result = await run_agent(f"In {APP}/small.py, what is LIMIT set to and what for?", required_paths=[f"{APP}/small.py"])
    assert result.stopped_reason == "final_answer" and result.evidence_coverage["complete"]
    assert select.await_count == 1
    assert "LIMIT = 3" in verify.await_args.args[0]
    assert result.source_chars and result.tool_calls_made[0]["name"] == "read_file"
