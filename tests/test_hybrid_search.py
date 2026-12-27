"""Tests for search by words, the merged ranking, and automatic re-indexing."""

import json
import os
import sys
from unittest.mock import AsyncMock

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import auto_index, config, hybrid_search, indexer, keyword_index
from app.main import app

APP = "owner/my_app"


@pytest.fixture(autouse=True)
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "KEYWORD_INDEX_PATH", tmp_path / "metrics" / "words.sqlite3")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "repos")
    (tmp_path / "repos" / APP / "src").mkdir(parents=True)
    return tmp_path


def found(query, **kwargs):
    return [row["path"] for row in keyword_index.search(query, **kwargs)]


def test_words_match_code_names_paths_and_word_forms():
    keyword_index.sync(APP, {
        f"{APP}/src/logRotation.py": ["def run():\n    pass"],
        f"{APP}/src/other.py": ["def rotate_logs(handler): ..."],
        f"{APP}/src/none.py": ["x = 1"],
    })
    assert found("log rotation") == [f"{APP}/src/logRotation.py", f"{APP}/src/other.py"]


def test_sync_replaces_changed_files_and_drops_deleted_ones():
    files = {f"{APP}/a.py": ["alpha"], f"{APP}/b.py": ["beta"]}
    assert keyword_index.sync(APP, files) == 2
    assert keyword_index.sync(APP, files) == 0
    assert keyword_index.sync(APP, {f"{APP}/a.py": ["gamma"]}) == 2
    assert found("alpha") == found("beta") == [] and found("gamma") == [f"{APP}/a.py"]


def test_sync_leaves_other_projects_and_notes_alone():
    keyword_index.sync("owner/my_app2", {"owner/my_app2/x.py": ["shared"]})
    keyword_index.put_note("context_note://context_note/n1", "shared note", APP)
    keyword_index.sync(APP, {})
    keyword_index.sync("", {"owner/my_app2/x.py": ["shared"]})
    assert set(found("shared")) == {"owner/my_app2/x.py", "context_note://context_note/n1"}


def test_repo_filter_keeps_its_files_and_its_notes():
    keyword_index.sync(APP, {f"{APP}/x.py": ["shared"]})
    keyword_index.sync("owner/other", {"owner/other/x.py": ["shared"]})
    keyword_index.put_note("context_note://context_note/n1", "shared", APP)
    keyword_index.put_note("context_note://context_note/n2", "shared", "owner/other")
    assert set(found("shared", repo=APP)) == {f"{APP}/x.py", "context_note://context_note/n1"}


@pytest.mark.parametrize("query", ["", "the and of", '"', "a* OR (", "NEAR("])
def test_odd_queries_do_not_fail(query):
    keyword_index.sync(APP, {f"{APP}/x.py": ["text"]})
    assert keyword_index.search(query) == []


def test_notes_are_added_from_their_records(tmp_path):
    records = tmp_path / "out" / "records"
    records.mkdir(parents=True)
    note = {"title": "Decision", "tags": ["storage"], "content": "Use halves.", "repo": APP}
    (records / "context_note-1.json").write_text(json.dumps({"request": note}))
    (records / "context_note-2.json").write_text("broken")
    assert keyword_index.sync_notes(records) == 1
    assert keyword_index.sync_notes(records) == 0
    assert found("storage decision", repo=APP) == ["context_note://context_note/context_note-1"]


@pytest.mark.asyncio
async def test_files_found_both_ways_come_first_and_appear_once(monkeypatch):
    rows = [("a.py", 0.9), ("a.py", 0.8), ("b.py", 0.7), ("c.py", 0.6)]
    monkeypatch.setattr(hybrid_search.supabase_vector, "search", AsyncMock(
        return_value=[{"path": f"{APP}/{path}", "chunk": f"{path} {score}", "similarity": score} for path, score in rows]))
    keyword_index.sync(APP, {f"{APP}/c.py": ["needle needle"], f"{APP}/d.py": ["needle and more words here"]})
    result = await hybrid_search.search("needle", [0.1], limit=3)
    assert [(row["path"][-4:], row["found_by"]) for row in result] == [("c.py", "both"), ("a.py", "meaning"), ("b.py", "meaning")]
    assert result[0]["similarity"] == 0.6 and result[1]["chunk"] == "a.py 0.9"


@pytest.mark.asyncio
async def test_a_search_limited_to_one_repo_returns_nothing_from_another(monkeypatch):
    keyword_index.put_note("context_note://context_note/n1", "x", APP)
    search = AsyncMock(return_value=[{"path": path, "chunk": "", "similarity": 0.5} for path in (
        "owner/my_app2/a.py", f"{APP}/a.py", "context_note://context_note/n1", "context_note://context_note/n2")])
    monkeypatch.setattr(hybrid_search.supabase_vector, "search", search)
    result = await hybrid_search.search("anything", [0.1], repo=APP)
    assert {row["path"] for row in result} == {f"{APP}/a.py", "context_note://context_note/n1"}
    assert search.await_args.args[1] == 200


@pytest.mark.asyncio
async def test_words_still_answer_when_the_vector_store_is_down(monkeypatch):
    keyword_index.sync(APP, {f"{APP}/x.py": ["needle"]})
    monkeypatch.setattr("app.routes.vector.supabase_vector.is_available", AsyncMock(return_value=False))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
        hit = (await http.post("/vector-search", json={"query": "needle"})).json()
        miss = (await http.post("/vector-search", json={"query": "nothing"})).json()
    assert hit["available"] is True and f"{APP}/x.py" in json.dumps(hit)
    assert miss["available"] is False


RESULT = {"indexed": 1, "errors": 0, "refused": False, "reason": ""}


@pytest.mark.asyncio
async def test_only_a_changed_project_is_indexed_again(paths, monkeypatch):
    run = AsyncMock(return_value=dict(RESULT))
    monkeypatch.setattr(indexer, "run", run)
    source = paths / "repos" / APP / "src" / "a.py"
    source.write_text("one = 1\n")
    await auto_index.index([APP])
    assert await auto_index.check_once() == []
    source.write_text("one = 1000\n")
    assert await auto_index.check_once() == [APP]
    assert await auto_index.check_once() == []
    source.unlink()
    assert await auto_index.check_once() == [APP]


@pytest.mark.asyncio
async def test_it_waits_while_the_engine_is_answering(paths, monkeypatch):
    monkeypatch.setattr(indexer, "run", AsyncMock(return_value=dict(RESULT)))
    await auto_index.index([APP])
    (paths / "repos" / APP / "src" / "a.py").write_text("x = 1\n")
    monkeypatch.setattr(type(auto_index.inference), "busy", lambda self: True)
    assert await auto_index.check_once() == []
    monkeypatch.setattr(type(auto_index.inference), "busy", lambda self: False)
    assert await auto_index.check_once() == [APP]


@pytest.mark.asyncio
async def test_a_refused_run_is_shown_and_tried_again(paths, monkeypatch):
    monkeypatch.setattr(indexer, "run", AsyncMock(return_value={**RESULT, "refused": True, "reason": "no space"}))
    await auto_index.index([APP])
    assert auto_index.projects()[APP]["problem"] == "no space"
    assert await auto_index.check_once() == [APP]


@pytest.mark.asyncio
async def test_a_single_folder_or_a_missing_project_is_not_kept_up_to_date(monkeypatch):
    monkeypatch.setattr(indexer, "run", AsyncMock(return_value=dict(RESULT)))
    await auto_index.index([f"{APP}/src", "owner/nowhere"])
    assert auto_index.projects() == {}
