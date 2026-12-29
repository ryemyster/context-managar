"""Tests for notes.py — curated notes can be replaced, archived, restored and expire; none is lost."""

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

import mcp_server
import stats_server
from app import config, keyword_index, notes
from app.main import app

NOTE = {"title": "Storage", "content": "Keep vectors at full precision.", "source": "session", "repo": "owner/app",
        "scope": "repo", "tags": ["storage"]}


class Store:
    """The search table, by path."""

    def __init__(self, monkeypatch):
        self.rows, self.archive, self.up, self.embeds, self.retires = {}, {}, True, True, True
        for name in ("stored_rows", "retire_rows", "store_artifact_record", "is_available"):
            monkeypatch.setattr(notes.supabase_vector, name, getattr(self, name))

    async def is_available(self):
        return self.up

    async def stored_rows(self, path):
        return ({path: {"hash": path}} if path in self.rows else {}) if self.up else None

    async def retire_rows(self, ids):
        if not self.retires:
            return False
        for path in ids:
            self.archive[path] = self.rows.pop(path)
        return True

    async def store_artifact_record(self, record, *, source_type):
        if not self.up:
            return []   # what the real one does when the store is not available
        if not self.embeds:
            return ["vector upsert failed"]
        self.rows[f"{source_type}://context_note/{os.path.basename(record)[:-5]}"] = open(record).read()
        return []


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
    return Store(monkeypatch)


async def call(path, **body):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
        return await http.post(path, json=body)


async def save(**changes):
    return (await call("/store-context-note", **{**NOTE, **changes})).json()["artifact_id"]


def searchable(word):
    return [row["path"].rsplit("/", 1)[1] for row in keyword_index.search(word)]


@pytest.mark.asyncio
async def test_list_and_open(store):
    first = await save()
    await save(title="Other", repo="owner/other", tags=[])
    listed = (await call("/notes", action="list", repo="owner/app")).json()
    assert [note["id"] for note in listed["notes"]] == [first] and listed["counts"]["active"] == 2
    assert "content" not in listed["notes"][0]
    assert (await call("/notes", action="open", note_id=first)).json()["note"]["content"] == NOTE["content"]
    assert (await call("/notes", action="list", tag="storage")).json()["total"] == 1


@pytest.mark.asyncio
async def test_replacing_a_note_leaves_only_the_new_version_in_search(store):
    old = await save()
    new = (await call("/notes", action="replace", note_id=old, content="Keep vectors at half precision.")).json()["note"]
    assert (new["title"], new["repo"], new["tags"], new["replaces"]) == ("Storage", "owner/app", ["storage"], old)
    assert searchable("vectors precision") == [new["id"]]
    assert set(store.rows) == {notes.search_path(new["id"])} and set(store.archive) == {notes.search_path(old)}
    before = notes.open_note(old)
    assert (before["state"], before["replaced_by"], before["content"]) == ("replaced", new["id"], NOTE["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["up", "embeds", "retires"])
async def test_the_old_note_stays_in_search_until_the_new_one_is_there(store, fault):
    old = await save()
    setattr(store, fault, False)
    reply = (await call("/notes", action="replace", note_id=old, content="Keep vectors at half precision.")).json()
    new = reply["note"]["id"]
    assert reply["warnings"] and reply["note"]["in_search"] is False
    assert notes.search_path(old) in store.rows and notes.open_note(old)["state"] == "active"
    assert await notes.finish_all() == []   # still broken: nothing is lost by trying

    setattr(store, fault, True)
    assert await notes.finish_all() == [new]
    assert set(store.rows) == {notes.search_path(new)} and searchable("vectors precision") == [new]
    assert notes.open_note(old)["replaced_by"] == new and notes.open_note(new)["in_search"] is True
    assert await notes.finish_all() == []   # done once


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["up", "embeds"])
async def test_a_new_note_that_could_not_be_stored_is_tried_again(store, fault):
    setattr(store, fault, False)
    reply = (await call("/store-context-note", **NOTE)).json()
    note = reply["artifact_id"]
    assert reply["warnings"] and store.rows == {}
    assert reply["warnings"][0] in mcp_server._summarize_payload("store_context_note", reply)
    assert (await call("/notes", action="replace", note_id=note, content="x")).status_code == 409
    setattr(store, fault, True)
    assert await notes.finish_all() == [note] and notes.search_path(note) in store.rows


@pytest.mark.asyncio
async def test_an_archived_note_is_not_put_back_by_a_retry(store):
    old = await save()
    store.embeds = False
    new = (await call("/notes", action="replace", note_id=old, content="x")).json()["note"]["id"]
    await call("/notes", action="archive", note_id=new)
    store.embeds = True
    assert await notes.finish_all() == []
    assert set(store.rows) == {notes.search_path(old)} and notes.open_note(old)["state"] == "active"


@pytest.mark.asyncio
async def test_archive_and_restore(store):
    note = await save()
    archived = (await call("/notes", action="archive", note_id=note, reason="no longer holds")).json()["note"]
    assert (archived["state"], archived["reason"]) == ("archived", "no longer holds")
    assert searchable("vectors") == [] and store.rows == {}
    keyword_index.sync_notes(config.OUTPUT_DIR / "records")
    assert searchable("vectors") == []   # the regular sync must not bring it back
    assert (await call("/notes", action="restore", note_id=note)).json()["note"]["state"] == "active"
    assert searchable("vectors") == [note] and notes.search_path(note) in store.rows


@pytest.mark.asyncio
async def test_nothing_changes_while_the_search_table_is_down(store):
    note, gone = await save(), await save(title="Gone")
    await call("/notes", action="archive", note_id=gone)
    store.up = False
    assert (await call("/notes", action="archive", note_id=note)).status_code == 409
    assert (await call("/notes", action="restore", note_id=gone)).status_code == 409
    assert notes.open_note(note)["state"] == "active" and notes.open_note(gone)["state"] == "archived"


@pytest.mark.asyncio
async def test_session_notes_expire_and_others_do_not(store):
    session, lasting, dated = await save(scope="session"), await save(), await save(expires_in_days=3)
    now = datetime.now(timezone.utc)
    assert await notes.expire(now) == []
    assert await notes.expire(now + timedelta(days=4)) == [dated]
    assert await notes.expire(now + timedelta(days=15)) == [session]
    assert await notes.expire(now + timedelta(days=4000)) == []
    assert notes.open_note(lasting)["state"] == "active"
    await notes.restore(session)
    assert await notes.expire(now + timedelta(days=15)) == []


@pytest.mark.asyncio
async def test_session_notes_from_before_the_rule_never_expire(store):
    note = await save(scope="session")
    path = config.OUTPUT_DIR / "records" / f"{note}.json"
    record = json.loads(path.read_text())
    del record["request"]["expires_at"]
    path.write_text(json.dumps(record))
    assert await notes.expire(datetime.now(timezone.utc) + timedelta(days=4000)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body, status", [
    ({"action": "open", "note_id": "../../../etc/passwd"}, 409),
    ({"action": "open", "note_id": "context_note-0123456789abcdef"}, 409),
    ({"action": "archive"}, 409),
    ({"action": "delete", "note_id": "x"}, 422),
])
async def test_wrong_requests_are_refused(store, body, status):
    assert (await call("/notes", **body)).status_code == status


@pytest.mark.asyncio
async def test_a_replacement_needs_a_change_and_a_current_note(store):
    old = await save()
    assert (await call("/notes", action="replace", note_id=old)).status_code == 409
    await call("/notes", action="replace", note_id=old, content="new")
    assert (await call("/notes", action="replace", note_id=old, content="newer")).status_code == 409
    assert len(store.rows) == 1


@pytest.mark.asyncio
async def test_the_dashboard_and_the_tool_show_notes(store):
    note = await save()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=stats_server.app), base_url="http://localhost") as http:
        assert (await http.get("/api/notes")).json()["counts"]["active"] == 1
        assert (await http.get(f"/api/notes/{note}")).json()["content"] == NOTE["content"]
        assert (await http.get("/api/notes/context_note-0123456789abcdef")).status_code == 404
    text = mcp_server._summarize_payload("manage_notes", (await call("/notes", action="list")).json())
    assert note in text and "Storage" in text


@pytest.mark.asyncio
async def test_a_project_can_be_named_by_path_or_bare_name(store, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    (tmp_path / "owner" / "app").mkdir(parents=True)
    saved = {await save(repo=name) for name in ("owner/app", f"{tmp_path}/owner/app", "app")}
    await save(repo="unknown-project")
    listed = (await call("/notes", action="list", repo="owner/app")).json()["notes"]
    assert {note["id"] for note in listed} == saved
    assert len(keyword_index.search("vectors", repo="owner/app")) == 3


def test_notes_indexed_under_an_old_project_name_are_corrected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    records = tmp_path / "records"
    records.mkdir()
    (records / "context_note-1.json").write_text(json.dumps({"request": {**NOTE, "repo": f"{tmp_path}/owner/app"}}))
    keyword_index.put_note("context_note://context_note/context_note-1", "x", f"{tmp_path}/owner/app")
    assert keyword_index.sync_notes(records) == 1 and keyword_index.sync_notes(records) == 0
    assert keyword_index.note_repos() == {"context_note://context_note/context_note-1": "owner/app"}
