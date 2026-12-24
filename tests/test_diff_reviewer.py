import json
import os
import sys
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import diff_reviewer


def test_build_diff_manifest_uses_full_diff_and_classifies_test_files():
    diff = """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1 +1 @@
-old
+new
""" + ("x" * 200) + """
diff --git a/tests/test_auth.py b/tests/test_auth.py
--- a/tests/test_auth.py
+++ b/tests/test_auth.py
@@ -1 +1 @@
-old
+new
"""

    manifest = diff_reviewer.build_diff_manifest(diff)

    assert manifest["files_touched"] == ["app/auth.py", "tests/test_auth.py"]
    assert manifest["file_count"] == 2
    assert manifest["source_files"] == ["app/auth.py"]
    assert manifest["test_files"] == ["tests/test_auth.py"]


@pytest.mark.asyncio
async def test_review_diff_returns_deterministic_manifest(monkeypatch):
    monkeypatch.setattr(
        diff_reviewer.inference,
        "generate_reasoning",
        AsyncMock(return_value='{"summary":"Changed auth.","risks":["May miss headers."],"test_recommendations":["Run auth tests."]}'),
    )

    result = await diff_reviewer.review_diff(
        """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1 +1 @@
-old
+new
"""
    )

    assert result["diff_manifest"]["file_count"] == 1
    assert result["files_touched"] == ["app/auth.py"]
    assert result["risk_findings"] == [
        {"category": "generic_hardening", "description": "May miss headers."}
    ]


@pytest.mark.asyncio
async def test_review_diff_constrains_model_output_to_its_json_contract(monkeypatch):
    generate = AsyncMock(return_value='{"summary":"s","risks":[],"test_recommendations":[]}')
    monkeypatch.setattr(diff_reviewer.inference, "generate_reasoning", generate)

    await diff_reviewer.review_diff("diff --git a/x.py b/x.py\n+new\n")

    schema = generate.await_args.kwargs["response_schema"]
    assert schema["required"] == ["summary", "risks", "test_recommendations"]


def file_diff(name, lines, start=1):
    body = "".join(f"+{line}\n" for line in lines)
    return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -{start},0 +{start},{len(lines)} @@\n{body}"


@pytest.fixture
def model(monkeypatch):
    """Records every prompt; the review names what it saw."""
    prompts = []

    async def generate(prompt, response_schema=None):
        prompts.append(prompt)
        return json.dumps({"summary": f"part {len(prompts)}", "risks": [f"risk {len(prompts)}"],
                           "test_recommendations": ["run tests"]})

    monkeypatch.setattr(diff_reviewer.inference, "generate_reasoning", generate)
    monkeypatch.setattr(diff_reviewer.config, "DIFF_MAX_CHARS", 500)
    return prompts


@pytest.mark.asyncio
async def test_every_line_of_a_large_diff_reaches_the_model(model):
    lines = [f"value_{n} = {n}" for n in range(120)]
    diff = file_diff("app/big.py", lines) + file_diff("docs/guide.md", ["The last file."])

    result = await diff_reviewer.review_diff(diff)

    seen = "\n".join(model)
    assert all(f"+{line}\n" in seen for line in lines)
    assert "+The last file." in seen
    assert len(model) == result["diff_manifest"]["parts"] == result["diff_manifest"]["parts_reviewed"] > 3
    assert result["not_reviewed"] == [] and result["diff_manifest"]["truncated_for_model"] is False
    assert result["risks"] == [f"risk {n + 1}" for n in range(len(model))]
    assert result["risk_findings"][0]["files"] == ["app/big.py"]
    assert result["test_recommendations"] == ["run tests"]


def test_no_part_is_longer_than_the_limit():
    diff = file_diff("a.py", ["x" * 40] * 60) + file_diff("b.py", ["y"]) + file_diff("c.py", ["z" * 900])
    parts, notes = diff_reviewer.split_diff(diff, 500)

    assert max(len(text) for _, text in parts) <= 500
    assert notes == ["c.py: very long lines were cut"]


def test_small_neighbouring_files_share_a_part():
    parts, _ = diff_reviewer.split_diff(file_diff("a.py", ["1"]) + file_diff("b.py", ["2"]), 500)
    assert [files for files, _ in parts] == [["a.py", "b.py"]]


@pytest.mark.asyncio
async def test_generated_files_are_skipped_and_named(model):
    diff = file_diff("web/pnpm-lock.yaml", ["x"] * 500) + file_diff("a.py", ["1"])
    result = await diff_reviewer.review_diff(diff)

    assert len(model) == 1 and "pnpm-lock" not in model[0]
    assert result["diff_manifest"]["generated_files_skipped"] == ["web/pnpm-lock.yaml: generated file, skipped"]
    assert result["not_reviewed"] == []


@pytest.mark.asyncio
async def test_running_out_of_time_is_reported_first(model, monkeypatch):
    monkeypatch.setattr(diff_reviewer.config, "DIFF_REVIEW_BUDGET_S", 0)
    diff = file_diff("a.py", ["a" * 40] * 10) + file_diff("z.md", ["z" * 40] * 10)
    result = await diff_reviewer.review_diff(diff)

    assert result["diff_manifest"]["parts_reviewed"] == 1
    assert result["diff_manifest"]["truncated_for_model"] is True
    assert result["summary"].startswith("[NOT FULLY REVIEWED: time limit reached")
    assert "z.md" in result["not_reviewed"][0]
    assert result["model_error"] is False


@pytest.mark.asyncio
async def test_a_failed_part_does_not_hide_the_others(monkeypatch):
    monkeypatch.setattr(diff_reviewer.config, "DIFF_MAX_CHARS", 500)
    generate = AsyncMock(side_effect=["[timeout]", '{"summary":"ok","risks":[],"test_recommendations":[]}'])
    monkeypatch.setattr(diff_reviewer.inference, "generate_reasoning", generate)
    result = await diff_reviewer.review_diff(file_diff("a.py", ["a" * 40] * 8) + file_diff("b.py", ["b" * 40] * 8))

    assert result["not_reviewed"] == ["a.py: [timeout]"]
    assert result["summary"].endswith("b.py: ok")
    assert result["model_error"] is False


@pytest.mark.asyncio
async def test_model_error_when_nothing_was_reviewed(monkeypatch):
    monkeypatch.setattr(diff_reviewer.inference, "generate_reasoning", AsyncMock(return_value="[timeout]"))
    result = await diff_reviewer.review_diff(file_diff("a.py", ["1"]))

    assert result["model_error"] is True
    assert result["summary"] == "[timeout]"


@pytest.mark.asyncio
async def test_names_in_changed_documents_are_checked_against_the_code(model, tmp_path, monkeypatch):
    monkeypatch.setattr(diff_reviewer.config, "REPO_ROOT", tmp_path)
    for name, content in {
        "owner/repo/docs/guide.md": "# Guide\nCall `loadConfig()` in `src/main.ts`.\nCall `oldLoader()`.\n",
        "owner/repo/src/main.ts": "export function loadConfig() {}\n",
        "owner/other/docs/guide.md": "# Another guide\n",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    lines = ["Call `loadConfig()` in `src/main.ts`.", "Call `oldLoader()`."]
    diff = file_diff("docs/guide.md", lines, start=2) + file_diff("CHANGELOG.md", ["Removed `ancientLoader()`."])

    check = (await diff_reviewer.review_diff(diff))["document_check"]
    assert check == {
        "repository": "owner/repo",
        "documents": ["docs/guide.md"],
        "names_not_found": [{"document": "docs/guide.md", "line": 3, "name": "oldLoader"}],
    }

    unknown = file_diff("docs/guide.md", ["Not on disk."])
    assert "skipped" in (await diff_reviewer.review_diff(unknown))["document_check"]
    assert (await diff_reviewer.review_diff(file_diff("a.py", ["1"])))["document_check"] == {}
